#pragma once
#include "engine_ctrl.h"
#include "engine_state.h"

namespace kimi::vision {

// A failed image vote is request-local. Only failure of the command channel
// itself prevents the followers from returning to their command loop.
inline int agree_image(KimiEngine& e, int status, uint64_t digest = 0, bool check_cancel = false) {
    const auto cancel = check_cancel ? e.vision.cancel : nullptr;
    if (e.has_ctrl) return kimi_comm_v5_vision_vote(e.comm, status, digest, cancel, e.vision.cancel_context);
    return cancel && cancel(e.vision.cancel_context) ? KIMI_BATCH_ERR_VISION_TRANSFER : status;
}

inline int agree_plan(KimiEngine& e) {
    auto& v = e.vision;
    const auto& p = v.patch_plan;
    const bool valid = v.enabled && p.valid(v.rank, v.max_rows) && !v.single_active && v.lease.owner == UINT32_MAX;
    return agree_image(e, valid ? KIMI_BATCH_OK : KIMI_BATCH_ERR_VISION_TRANSFER, valid ? p.digest() : 0);
}

inline int stage_patches(KimiEngine& e, const KimiVisionImage* input, uint32_t hit) {
    auto& v = e.vision;
    const auto& p = v.patch_plan;
    const void* send[ServingTower::max_images]{};
    void* recv[ServingTower::max_images]{};
    size_t sizes[ServingTower::max_images]{};
    size_t offset = 0;
    const auto first = p.first_uncached(v.positions, hit);
    uint32_t count = 0;
    for (uint32_t i = 0; i < p.count; ++i) {
        const auto& im = p.images[i];
        v.staged[i] = {nullptr, im.floats(), im.gh, im.gw};
        if (i < first) continue;
        sizes[count] = im.floats() * sizeof(float);
        if (!e.cfg.rank) send[count] = input[i].patches;
        if (e.cfg.rank == v.rank) {
            if (v.rank) recv[count] = v.received.get() + offset;
            v.staged[i].patches = v.rank ? static_cast<float*>(recv[count]) : input[i].patches;
        }
        offset += im.floats();
        ++count;
    }
    int status = KIMI_BATCH_OK;
    if (v.rank && count) {
        const auto sent = kimi_comm_v5_vision_transfer(e.comm, v.rank, count, send, recv, sizes,
                                                       v.cancel, v.cancel_context);
        if (sent < 0) return KIMI_BATCH_ERR_RDMA;
        if (!sent) status = KIMI_BATCH_ERR_VISION_TRANSFER;
    }
    if (!status && e.cfg.rank == v.rank) {
        for (uint32_t i = first; i < p.count; ++i)
            if (!p.images[i].matches(v.staged[i].patches))
                status = KIMI_BATCH_ERR_VISION_TRANSFER;
    }
    return agree_image(e, status, 0, true);
}

inline int send_plan(KimiEngine& e, const KimiVisionImage* input, uint32_t count,
                        uint32_t rows, const uint64_t (*hashes)[2]) {
    auto& p = e.vision.patch_plan;
    p = {e.vision.rank, rows, count, 0, {}};
    for (uint32_t i = 0; i < count; ++i) {
        auto& im = p.images[i];
        im.gh = input[i].gh;
        im.gw = input[i].gw;
        if (hashes) std::copy_n(hashes[i], 2, im.hash);
        else kimi_vision::image_content_hash(input[i].patches, input[i].num_floats, im.gh, im.gw, im.hash);
    }
    ctrl::CtrlCmd cmd{ctrl::CTRL_VISION_PLAN, 0, 0, 0};
    if (e.has_ctrl && (!kimi_comm_v5_bcast_ctrl(e.comm, &cmd, sizeof(cmd)) ||
                       !kimi_comm_v5_bcast_ctrl(e.comm, &p, sizeof(p)))) return KIMI_BATCH_ERR_RDMA;
    return agree_plan(e);
}

// Caller holds the workspace lock until projection and its status vote finish.
inline int project_staged(KimiEngine& e, uint32_t hit) {
    auto& v = e.vision;
    int status = KIMI_BATCH_OK;
    if (e.cfg.rank == v.rank) {
        try {
            if (!v.ensure_workspace(e.stream_main)) status = KIMI_BATCH_ERR_VISION_WORKSPACE;
            else if (!v.project(v.staged, v.patch_plan.count, e.stream_main, hit)) status = KIMI_BATCH_ERR_CUDA;
        } catch (const std::exception&) {
            (void)cudaStreamSynchronize(e.stream_main);
            status = KIMI_BATCH_ERR_CUDA;
        }
    }
    return agree_image(e, status);
}

inline int project_batch(KimiEngine& e, uint32_t sid, uint32_t hit, const KimiVisionImage* input) {
    auto& v = e.vision;
    if (v.lease.owner != sid) return KIMI_BATCH_OK;
    const int staged = stage_patches(e, input, hit);
    if (staged) return staged;
    std::lock_guard<std::mutex> lock(v.workspace_mutex);
    const int rc = project_staged(e, hit);
    if (!rc) v.lease.rows = v.descriptor(v.patch_plan.rows);
    return rc;
}

inline int install_single(KimiEngine& e, uint32_t rows, const KimiVisionImage* input) {
    auto& v = e.vision;
    if (rows) {
        const int staged = stage_patches(e, input, 0);
        if (staged) return staged;
    }
    std::lock_guard<std::mutex> lock(v.workspace_mutex);
    if (rows) {
        const int rc = project_staged(e, 0);
        if (rc) return rc;
        e.pending_vision_inject = v.descriptor(rows);
    } else {
        e.clear_prefill_vision_inject();
    }
    v.set_single_active(rows != 0);
    return KIMI_BATCH_OK;
}

inline int receive_vision(KimiEngine& e, const ctrl::CtrlCmd& cmd) {
    auto& v = e.vision;
    if (cmd.op == ctrl::CTRL_VISION_PLAN) {
        if (!kimi_comm_v5_recv_ctrl(e.comm, &v.patch_plan, sizeof(v.patch_plan))) return KIMI_BATCH_ERR_RDMA;
        return agree_plan(e);
    }
    if (!v.enabled || cmd.count > v.max_rows || (cmd.count && cmd.count != v.patch_plan.rows))
        return KIMI_BATCH_ERR_STATE;
    if (cmd.count && !kimi_comm_v5_recv_ctrl(e.comm, v.positions, size_t(cmd.count) * sizeof(uint32_t)))
        return KIMI_BATCH_ERR_RDMA;
    return install_single(e, cmd.count, nullptr);
}
}  // namespace kimi::vision
