/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "mockcpp/mokc.h"
#include <mockcpp/mockcpp.hpp>
#include <cstdint>

#include "adapter_rts.h"
#include "common/process_exit_flag.h"

namespace {

// 隔离设备级 teardown 失败标记与 ProcessExitFlag，保证用例间互不影响
struct TeardownKernelGuardFixture : public testing::Test {
    static int32_t hrtGetDeviceCalls;
    static int32_t mockDevice;
    void SetUp() override
    {
        mockDevice = 0;
        MOCKER(hrtGetDevice).stubs().will(invoke(+[](int32_t* deviceId) -> HcclResult {
            ++hrtGetDeviceCalls;
            *deviceId = mockDevice;
            return HCCL_SUCCESS;
        }));
        hcomm::ResetTeardownKernelFailed();
        hcomm::ProcessExitFlag::ResetForTest();
        hrtGetDeviceCalls = 0; // 不计 SetUp 内复位产生的调用
    }
    void TearDown() override
    {
        hcomm::ResetTeardownKernelFailed();
        hcomm::ProcessExitFlag::ResetForTest();
        GlobalMockObject::verify();
        GlobalMockObject::reset();
    }
};
int32_t TeardownKernelGuardFixture::hrtGetDeviceCalls = 0;
int32_t TeardownKernelGuardFixture::mockDevice = 0;

TEST_F(TeardownKernelGuardFixture, LaunchSuccessDoesNotSetFlag)
{
    uint32_t calls = 0;
    auto successLaunch = [&calls]() {
        ++calls;
        return HCCL_SUCCESS;
    };
    EXPECT_EQ(hcomm::LaunchTeardownKernel(successLaunch), HCCL_SUCCESS);
    EXPECT_EQ(hcomm::LaunchTeardownKernel(successLaunch), HCCL_SUCCESS);
    EXPECT_EQ(calls, 2U); // 成功不置位：两次均下发
}

TEST_F(TeardownKernelGuardFixture, LaunchFailureSetsDeviceFlag)
{
    uint32_t calls = 0;
    auto failingLaunch = [&calls]() {
        ++calls;
        return HCCL_E_INTERNAL;
    };
    EXPECT_NE(hcomm::LaunchTeardownKernel(failingLaunch), HCCL_SUCCESS);
    EXPECT_EQ(calls, 1U);

    uint32_t skippedCalls = 0;
    EXPECT_EQ(
        hcomm::LaunchTeardownKernel([&skippedCalls]() {
            ++skippedCalls;
            return HCCL_SUCCESS;
        }),
        HCCL_SUCCESS);
    EXPECT_EQ(skippedCalls, 0U); // 已置位：跳过
}

TEST_F(TeardownKernelGuardFixture, SecondLaunchSkippedAfterFailure)
{
    uint32_t calls = 0;
    auto failingLaunch = [&calls]() {
        ++calls;
        return HCCL_E_INTERNAL;
    };
    (void)hcomm::LaunchTeardownKernel(failingLaunch);
    EXPECT_EQ(calls, 1U);

    HcclResult ret = hcomm::LaunchTeardownKernel(failingLaunch);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(calls, 1U); // 未再下发
}

TEST_F(TeardownKernelGuardFixture, ProcessExitSkipsEvenWhenFlagClear)
{
    uint32_t calls = 0;
    auto launch = [&calls]() {
        ++calls;
        return HCCL_SUCCESS;
    };
    hcomm::ProcessExitFlag::SetExiting();
    HcclResult ret = hcomm::LaunchTeardownKernel(launch);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(calls, 0U);            // 未下发
    EXPECT_EQ(hrtGetDeviceCalls, 0); // 退出期未触达 RTS
}

TEST_F(TeardownKernelGuardFixture, ResetRelaunchesAfterReset)
{
    uint32_t calls = 0;
    auto failingLaunch = [&calls]() {
        ++calls;
        return HCCL_E_INTERNAL;
    };
    (void)hcomm::LaunchTeardownKernel(failingLaunch); // calls=1

    uint32_t skipped = 0;
    EXPECT_EQ(
        hcomm::LaunchTeardownKernel([&skipped]() {
            ++skipped;
            return HCCL_SUCCESS;
        }),
        HCCL_SUCCESS);
    EXPECT_EQ(skipped, 0U); // 置位后跳过

    hcomm::ResetTeardownKernelFailed();

    uint32_t afterReset = 0;
    EXPECT_EQ(
        hcomm::LaunchTeardownKernel([&afterReset]() {
            ++afterReset;
            return HCCL_SUCCESS;
        }),
        HCCL_SUCCESS);
    EXPECT_EQ(afterReset, 1U); // 复位后重新下发
}

TEST_F(TeardownKernelGuardFixture, DeviceFlagGatesAllTeardownLaunches)
{
    uint32_t calls = 0;
    auto failingLaunch = [&calls]() {
        ++calls;
        return HCCL_E_INTERNAL;
    };
    (void)hcomm::LaunchTeardownKernel(failingLaunch);

    // 第二次调用（模拟同设备其他资源销毁，如 channel 失败后 thread 销毁）同样跳过
    HcclResult ret = hcomm::LaunchTeardownKernel(failingLaunch);
    EXPECT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(calls, 1U); // 未再下发
}

// 设备隔离：device 1 置位失败不影响 device 0；device 0 上下文 Reset 不清 device 1 标记
TEST_F(TeardownKernelGuardFixture, FailureIsolatedPerDevice)
{
    mockDevice = 1;
    (void)hcomm::LaunchTeardownKernel([]() {
        return HCCL_E_INTERNAL;
    }); // 置位 device 1

    mockDevice = 0;
    uint32_t calls = 0;
    auto successLaunch = [&calls]() {
        ++calls;
        return HCCL_SUCCESS;
    };
    EXPECT_EQ(hcomm::LaunchTeardownKernel(successLaunch), HCCL_SUCCESS);
    EXPECT_EQ(calls, 1U); // device 0 未受影响：正常下发

    hcomm::ResetTeardownKernelFailed(); // device 0 上下文复位

    mockDevice = 1;
    uint32_t skipped = 0;
    EXPECT_EQ(
        hcomm::LaunchTeardownKernel([&skipped]() {
            ++skipped;
            return HCCL_SUCCESS;
        }),
        HCCL_SUCCESS);
    EXPECT_EQ(skipped, 0U);             // device 1 标记未被误清：跳过
    hcomm::ResetTeardownKernelFailed(); // 清理 device 1
}

struct TeardownKernelGuardFallbackFixture : public testing::Test {
    void SetUp() override
    {
        // hrtGetDevice 失败 → DeviceSlot 返回兜底槽（无法确定设备时的专用位置）
        MOCKER(hrtGetDevice).stubs().will(returnValue(HCCL_E_RUNTIME));
        hcomm::ResetTeardownKernelFailed();
        hcomm::ProcessExitFlag::ResetForTest();
    }
    void TearDown() override
    {
        hcomm::ResetTeardownKernelFailed();
        hcomm::ProcessExitFlag::ResetForTest();
        GlobalMockObject::verify();
        GlobalMockObject::reset();
    }
};

TEST_F(TeardownKernelGuardFallbackFixture, FallbackSlotSetAndResetSelfConsistent)
{
    (void)hcomm::LaunchTeardownKernel([]() {
        return HCCL_E_INTERNAL;
    }); // 兜底槽置位

    uint32_t skipped = 0;
    EXPECT_EQ(
        hcomm::LaunchTeardownKernel([&skipped]() {
            ++skipped;
            return HCCL_SUCCESS;
        }),
        HCCL_SUCCESS);
    EXPECT_EQ(skipped, 0U); // 兜底槽置位：跳过

    hcomm::ResetTeardownKernelFailed(); // 同时清当前槽与兜底槽

    uint32_t afterReset = 0;
    EXPECT_EQ(
        hcomm::LaunchTeardownKernel([&afterReset]() {
            ++afterReset;
            return HCCL_SUCCESS;
        }),
        HCCL_SUCCESS);
    EXPECT_EQ(afterReset, 1U); // 兜底槽清除后重新下发
}

} // namespace
