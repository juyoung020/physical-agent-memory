# 한 번 쓰는 확인: Rust FK(kin) ↔ MuJoCo cam_xpos/xmat · gripperframe, 기록된 관절값 전부(데모 44 개 + 쓸기 2 개)
# 실행: ~/skillarm/vla/.venv-tools/bin/python -I tools/py/fk_check.py
import json, glob, os, subprocess, math, numpy as np, mujoco
H = os.path.expanduser("~")
XML = H + "/skillarm/models/so101/so101_task_robot.xml"
m = mujoco.MjModel.from_xml_path(XML); d = mujoco.MjData(m)
names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names]
cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist"); site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
Q = []
for f in sorted(glob.glob(H + "/skillarm/vla/data/real_demo/eraser_1123/ep_*/meta.json")):
    Q += json.load(open(f))["state"][::5]
for s in ["sweep_1123", "sweep_1123b"]:
    Q += [e["state"] for e in json.load(open(H + f"/skillarm/vla/data/real_depth/{s}/index.json"))]
Qr = [list(q[:5]) + [-0.17453 + 1.91986 * q[5]] for q in Q]
out = subprocess.run([H + "/skillarm-memory/target/release/examples/fk", XML], input="\n".join(" ".join(map(str, q)) for q in Qr), capture_output=True, text=True).stdout.split("\n")
ep = er = et = 0
for q, line in zip(Qr, out):
    v = np.array(list(map(float, line.split())))
    for i in range(6): d.qpos[qadr[i]] = q[i]
    mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
    ep = max(ep, np.abs(v[:3] - d.cam_xpos[cam]).max()); er = max(er, np.abs(v[3:12] - d.cam_xmat[cam]).max()); et = max(et, np.abs(v[12:15] - d.site_xpos[site]).max())
print(f"poses {len(Qr)}: camera pos max|diff| {ep:.2e} m, rot max|diff| {er:.2e}, gripperframe max|diff| {et:.2e} m")
