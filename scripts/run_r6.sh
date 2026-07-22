#!/bin/bash
# R6 collection runner (script file — see pkill self-match note in run_freerun.sh)
REPO=/home/michael/Desktop/shahar/kr6-ros
VP=/home/michael/Desktop/shahar/act/.venv/bin/python
LOGDIR=${KR6_LOGDIR:-/tmp}
source /opt/ros/humble/setup.bash
source $REPO/ros2_ws/install/setup.bash
set -u
cleanup() {
  pkill -f "[k]r6_sim.sim_node" 2>/dev/null
  pkill -f "[k]r6_executor.executor_node" 2>/dev/null
  pkill -f "[k]r6_policy.policy_node" 2>/dev/null
}
cleanup; sleep 2
nohup $VP -m kr6_sim.sim_node --ros-args -p "obs_cameras:=[cam_lift,cam_side_ny,cam_top]" > $LOGDIR/r6_sim.log 2>&1 &
nohup $VP -m kr6_executor.executor_node > $LOGDIR/r6_exec.log 2>&1 &
sleep 45
MUJOCO_GL=egl $VP $REPO/ros2_ws/src/kr6_eval/kr6_eval/r6_collect.py
RC=$?
cleanup
exit $RC
