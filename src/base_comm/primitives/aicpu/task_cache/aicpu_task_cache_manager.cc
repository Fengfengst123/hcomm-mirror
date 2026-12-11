/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aicpu_task_cache_manager.h"

#include "log.h"

namespace hcomm {

// 全局变量定义
AicpuTaskCache AicpuTaskCacheManager::aicpuTaskCache;

// 全局线程变量定义
thread_local std::string AicpuTaskCacheManager::cacheTag = "";
thread_local bool AicpuTaskCacheManager::isHit = false;
thread_local AicpuTaskCacheEntry* AicpuTaskCacheManager::cacheEntryPtr = nullptr;
thread_local bool AicpuTaskCacheManager::recordingStopped_ = false;
std::atomic<AicpuTaskCacheManager::GetChannelRemoteRankIdCallback>
    AicpuTaskCacheManager::getChannelRemoteRankIdCallback_{nullptr};

bool AicpuTaskCacheManager::NeedCacheTask() { return !isHit && cacheEntryPtr != nullptr; }

void AicpuTaskCacheManager::ResetCacheContext()
{
    cacheTag.clear();
    isHit = false;
    cacheEntryPtr = nullptr;
    recordingStopped_ = false;
}

HcclResult AicpuTaskCacheManager::StopRecordingOverLimit()
{
    HCCL_WARNING(
        "[AicpuTaskCacheManager][%s] entry exceeded limit after recording batch, discard cacheTag[%s], "
        "recordedBytes[%llu], entryLimit[%llu]",
        __func__, cacheTag.c_str(), cacheEntryPtr->GetEntryBytes(), MAX_RECORDING_ENTRY_BYTES);
    // 只丢弃未记账的录制副本。保留 tag，供本轮 End 校验；后续任务继续下发。
    CHK_RET(aicpuTaskCache.ClearEntry(cacheTag.c_str(), false));
    cacheEntryPtr = nullptr;
    recordingStopped_ = true;
    return HCCL_SUCCESS;
}

HcclResult AicpuTaskCacheManager::AddWqeArray(
    Hccl::UbConnLite* ubConnLitePtr, Hccl::UbTransportLiteImpl* ubTransportLiteImplPtr,
    const std::vector<Hccl::WqeTask>& wqeTasks, const uint32_t streamId, const uint32_t dbSqeIdx,
    const bool isReportTask, const Hccl::DbSqeProfInfo& dbSqeProfInfo)
{
    // WQE 展开期间可能触发其他流的 SQE 下发，导致录制停止；旧的录制快照不能阻止 doorbell 下发。
    if (recordingStopped_) {
        return HCCL_SUCCESS;
    }
    // 注意: 只有需要cache task时, UbTransportLiteImpl才会调用本函数
    CHK_PRT_RET(
        NeedCacheTask() == false,
        HCCL_ERROR(
            "[AicpuTaskCacheManager][AddWqeArray] should not invoke if isHit[%d] cacheEntryPtr[0x%llx]", isHit,
            cacheEntryPtr),
        HCCL_E_INTERNAL);

    CHK_PTR_NULL(ubConnLitePtr);
    CHK_RET(cacheEntryPtr->AddWqeArray(
        ubConnLitePtr, ubTransportLiteImplPtr, wqeTasks, streamId, dbSqeIdx, isReportTask, dbSqeProfInfo));
    if (cacheEntryPtr->GetEntryBytes() > MAX_RECORDING_ENTRY_BYTES) {
        return StopRecordingOverLimit();
    }

    return HCCL_SUCCESS;
}

HcclResult AicpuTaskCacheManager::AddSqeArray(
    Hccl::RtsqA5* rtsqPtr, const std::shared_ptr<hccl::AicpuTsThread>& thread, const uint64_t sqeCount,
    const uint8_t* sqeArray, const uint32_t streamId, const u64* sqeTransports, const u8* sqeLinkTypes,
    const u8* sqeTransportTypes)
{
    if (recordingStopped_) {
        return HCCL_SUCCESS;
    }
    // 注意: 只有需要cache task时, RtsqA5才会调用本函数
    CHK_PRT_RET(
        NeedCacheTask() == false,
        HCCL_ERROR(
            "[AicpuTaskCacheManager][AddSqeArray] should not invoke if isHit[%d] cacheEntryPtr[0x%llx]", isHit,
            cacheEntryPtr),
        HCCL_E_INTERNAL);

    CHK_PTR_NULL(rtsqPtr);
    CHK_PTR_NULL(thread.get());
    CHK_PTR_NULL(sqeTransports);
    CHK_PTR_NULL(sqeLinkTypes);
    CHK_PTR_NULL(sqeTransportTypes);
    CHK_RET(cacheEntryPtr->AddSqeArray(
        rtsqPtr, thread, sqeCount, sqeArray, streamId, sqeTransports, sqeLinkTypes, sqeTransportTypes));
    if (cacheEntryPtr->GetEntryBytes() > MAX_RECORDING_ENTRY_BYTES) {
        return StopRecordingOverLimit();
    }

    return HCCL_SUCCESS;
}

void AicpuTaskCacheManager::RegisterGetChannelRemoteRankIdCallback(GetChannelRemoteRankIdCallback callback)
{
    getChannelRemoteRankIdCallback_.store(callback, std::memory_order_release);
    HCCL_INFO("[AicpuTaskCacheManager][%s] callback registered[%d]", __func__, callback != nullptr);
}

HcclResult AicpuTaskCacheManager::GetChannelRemoteRankId(ChannelHandle channelHandle, u32& remoteRankId)
{
    HCCL_DEBUG(
        "[AicpuTaskCacheManager][%s] query channelHandle[0x%llx]", __func__,
        static_cast<unsigned long long>(channelHandle));
    GetChannelRemoteRankIdCallback callback = getChannelRemoteRankIdCallback_.load(std::memory_order_acquire);
    CHK_PRT_RET(
        callback == nullptr,
        HCCL_ERROR(
            "[AicpuTaskCacheManager][GetChannelRemoteRankId] callback is not registered, channelHandle[0x%llx]",
            static_cast<unsigned long long>(channelHandle)),
        HCCL_E_INTERNAL);
    HcclResult ret = callback(channelHandle, remoteRankId);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR(
            "[AicpuTaskCacheManager][%s] channelHandle[0x%llx] lookup failed, ret[%d]", __func__,
            static_cast<unsigned long long>(channelHandle), ret),
        ret);
    HCCL_DEBUG(
        "[AicpuTaskCacheManager][%s] channelHandle[0x%llx] found remoteRankId[%u]", __func__,
        static_cast<unsigned long long>(channelHandle), remoteRankId);
    return HCCL_SUCCESS;
}

} // namespace hcomm
