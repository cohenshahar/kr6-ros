"""GATE R6: oracle demo collection THROUGH the ROS chain.

Two-role protocol (mirrors nt16 collect + roundtrip in one pass):
  1. The frozen oracle (nt16/oracle.py, untouched) plans and records an
     episode OFFLINE in its own scene — same collection seeds (20000+ base),
     failures discarded exactly like collect.py. Its product: the 7-D action
     stream + exact initial object poses + the oracle's own success.
  2. The ROS chain then EXECUTES that action stream as the system of record:
     reset_to_state (bit-exact object poses + preroll) -> per action:
     solve_ik -> apply_joint. The demo npz (frames / frames_front|side|top /
     actions / ee / obj_qpos_init) is written from the ROS observations —
     the dataset "collected through ROS". Success predicate: sim's in_crate.

Gate: ROS-side replay success >= 25/30 (the pre-agreed RT bar), and the
shard passes the frozen offline roundtrip.py schema check.
"""
from __future__ import annotations

import json
import os
import sys
import time

VENV_SP = os.environ.get(
    "KR6_VENV_SP",
    "/home/michael/Desktop/shahar/act/.venv/lib/python3.10/site-packages")
NT16_DIR = os.environ.get(
    "KR6_NT16_DIR", "/home/michael/Desktop/shahar/vla-sim-playground/nt16")
for p in (VENV_SP, NT16_DIR, os.path.dirname(NT16_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import rclpy
from rclpy.node import Node

from kr6_msgs.srv import ApplyJoint, FinishEpisode, GetObs, ResetToState, SolveIK

REPO = "/home/michael/Desktop/shahar/kr6-ros"
OUT = f"{REPO}/results/r6_demos/sys00_box"
SYSTEM_ID, TASK, N_KEEP, MAX_ATTEMPTS = 0, "box", 30, 60
EXTRA_VIEWS = {"frames_front": "cam_lift", "frames_side": "cam_side_ny",
               "frames_top": "cam_top"}


class RosChain(Node):
    def __init__(self):
        super().__init__("r6_collect_client")
        self.cli = {
            "reset_state": self.create_client(ResetToState, "/kr6/reset_to_state"),
            "obs": self.create_client(GetObs, "/kr6/get_obs"),
            "ik": self.create_client(SolveIK, "/kr6/solve_ik"),
            "joint": self.create_client(ApplyJoint, "/kr6/apply_joint"),
            "finish": self.create_client(FinishEpisode, "/kr6/finish_episode"),
        }
        for name, c in self.cli.items():
            assert c.wait_for_service(timeout_sec=180.0), f"service {name} missing"

    def call(self, name, req):
        fut = self.cli[name].call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=900.0)
        assert fut.done(), f"{name} timed out"
        r = fut.result()
        assert getattr(r, "ok", True), f"{name} returned ok=False"
        return r


def img_to_np(img):
    return np.frombuffer(bytes(img.data), dtype=np.uint8).reshape(
        img.height, img.width, 3)


def oracle_episode(scene, system, ep_seed):
    """Frozen-oracle offline pass: returns (ok, actions, obj_qpos_init)."""
    from oracle import run_pick_place, setup_episode
    from visibility import layout_ok
    from core import TASKS
    setup_episode(scene, system, ep_seed, TASK)
    ok_vis, _ = layout_ok(scene, TASKS[TASK]["obj"])
    if not ok_vis:
        return False, None, None, "not_visible"
    # setup_episode again: layout_ok rendered but did not step; oracle expects
    # the post-settle state exactly as collect.py produced it
    _, qpos_objs = setup_episode(scene, system, ep_seed, TASK)
    obj_qpos_init = np.array([qpos_objs[o]
                              for o in ("crate", "sealed_box", "ball")])
    ok, rec, info = run_pick_place(scene, TASK, record=True)
    if not ok:
        return False, None, None, info.get("reason")
    return True, np.array(rec.actions, dtype=np.float32), obj_qpos_init, "ok"


def ros_replay_record(cli, actions, obj_qpos_init, ep_idx):
    """Execute the oracle's actions through ROS; record the demo from obs."""
    r = cli.call("reset_state", ResetToState.Request(
        obj_qpos=[float(v) for v in obj_qpos_init.reshape(-1)], task=TASK))
    o = cli.call("obs", GetObs.Request())
    frames = {k: [] for k in ("frames", *EXTRA_VIEWS)}
    ee, done = [], False
    vac_prev = 0.0
    for a in actions:
        by_id = {img.header.frame_id: img for img in o.images}
        frames["frames"].append(img_to_np(o.images[0]))
        for key, cam in EXTRA_VIEWS.items():
            frames[key].append(img_to_np(by_id[cam]))
        f = o.flange_pose.position
        ee.append([f.x, f.y, f.z, vac_prev])
        ik = cli.call("ik", SolveIK.Request(
            action=[float(v) for v in a], qpos_full=list(o.qpos_full),
            flange_pose=o.flange_pose))
        o = cli.call("joint", ApplyJoint.Request(q_wp=list(ik.q_wp),
                                                 vacuum=ik.vacuum))
        vac_prev = 1.0 if a[6] > 0.5 else 0.0
        done = done or o.done
    cli.call("finish", FinishEpisode.Request(
        video_prefix=f"{REPO}/results/r6_videos/demo_{ep_idx:03d}"))
    return done, frames, np.array(ee, dtype=np.float32)


def main():
    from core import SceneV2, TASKS, load_systems
    system = load_systems()[SYSTEM_ID]
    scene = SceneV2(system)  # offline oracle pass: policy cam only — the
    # ROS chain is the recorder of the multi-view frames
    rclpy.init()
    cli = RosChain()
    os.makedirs(OUT, exist_ok=True)

    seed_base = 20000 + SYSTEM_ID * 1000 + list(TASKS).index(TASK) * 300
    manifest = dict(instruction=TASKS[TASK]["instruction"], task=TASK,
                    system=SYSTEM_ID, camera=system["camera"],
                    extra_views=EXTRA_VIEWS, collected_via="kr6-ros (R6)",
                    episodes=[])
    kept = attempts = ros_ok = 0
    t0 = time.time()
    while kept < N_KEEP and attempts < MAX_ATTEMPTS:
        ep_seed = seed_base + attempts
        attempts += 1
        ok, actions, obj_qpos_init, reason = oracle_episode(scene, system, ep_seed)
        if not ok:
            print(f"seed {ep_seed}: oracle {reason} — discarded", flush=True)
            continue
        success, frames, ee = ros_replay_record(cli, actions, obj_qpos_init, kept)
        ros_ok += bool(success)
        fname = f"demo_{kept:03d}.npz"
        np.savez_compressed(
            os.path.join(OUT, fname),
            frames=np.array(frames["frames"], dtype=np.uint8),
            frames_front=np.array(frames["frames_front"], dtype=np.uint8),
            frames_side=np.array(frames["frames_side"], dtype=np.uint8),
            frames_top=np.array(frames["frames_top"], dtype=np.uint8),
            actions=actions, ee=ee, obj_qpos_init=obj_qpos_init)
        manifest["episodes"].append(dict(file=fname, ep_seed=ep_seed,
                                         windows=len(actions),
                                         ros_replay_success=bool(success)))
        kept += 1
        print(f"seed {ep_seed}: kept #{kept} — ROS replay "
              f"{'PASS' if success else 'FAIL'} ({len(actions)} windows) "
              f"[total {ros_ok}/{kept}]", flush=True)
        with open(os.path.join(OUT, "manifest.json"), "w") as fh:
            json.dump(manifest, fh, indent=2)

    report = dict(gate="R6", demos_kept=kept, attempts=attempts,
                  ros_replay_ok=ros_ok, bar="25/30",
                  gate_pass=(kept == N_KEEP and ros_ok >= 25),
                  wall_s=round(time.time() - t0, 1), out=OUT)
    json.dump(report, open(f"{REPO}/results/r6_collect_roundtrip.json", "w"),
              indent=1)
    print(f"R6 {'PASS' if report['gate_pass'] else 'FAIL'}: "
          f"ROS replay {ros_ok}/{kept} (bar 25/30), attempts {attempts}")
    rclpy.shutdown()
    sys.exit(0 if report["gate_pass"] else 1)


if __name__ == "__main__":
    main()
