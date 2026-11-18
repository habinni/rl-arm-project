import os

TOTAL_LENGTH = 0.6      # 팔 전체 길이 [m] (관절 수와 무관)
TOTAL_MASS = 0.6        # 팔 전체 질량 [kg] (링크 길이에 비례해 나눔)
GEAR = 0.3              # 모터 최대 토크 [N·m] (ctrl 1.0일 때)
DAMPING = 0.05          # 관절 감쇠 [N·m·s/rad]
ARMATURE = 0.005        # 모터 회전자 관성 [kg·m²] (4관절 발산 방지)
TIMESTEP = 0.01         # 물리 계산 간격 [s]
GOAL = (0.2, 0.4)       # 목표 위치 (x, y) [m], 2관절로도 닿는 곳

LINK_COLORS = [".2 .45 .85 1", ".95 .6 .15 1", ".3 .7 .35 1", ".8 .3 .6 1",
               ".5 .5 .5 1", ".6 .4 .2 1"]


def make_arm_xml(n_joints=2, total_length=TOTAL_LENGTH, total_mass=TOTAL_MASS,
                 gear=GEAR, damping=DAMPING, armature=ARMATURE, timestep=TIMESTEP, goal=GOAL):  # n관절 평면 팔 MJCF 문자열 생성
    if n_joints < 1:
        raise ValueError("n_joints는 1 이상")
    link = total_length / n_joints   # 링크 하나 길이
    mass = total_mass / n_joints     # 링크 하나 질량

    body_xml = ""
    for i in reversed(range(n_joints)):   # 바깥 링크부터 안쪽으로 중첩
        pos = "0 0 0" if i == 0 else f"{link:.6f} 0 0"   # 부모 링크 끝에 붙임
        color = LINK_COLORS[i % len(LINK_COLORS)]
        tip = ""
        if i == n_joints - 1:   # 마지막 링크 끝 = 팔 끝
            tip = (f'<site name="tip" pos="{link:.6f} 0 0" size=".012" rgba="1 .1 .1 1"/>')
        body_xml = f"""
      <body name="link{i}" pos="{pos}">
        <joint name="j{i}" type="hinge" axis="0 0 1" damping="{damping}" armature="{armature}"/>
        <geom name="link{i}" type="capsule" fromto="0 0 0 {link:.6f} 0 0" size=".015"
              mass="{mass:.6f}" rgba="{color}"/>
        {tip}{body_xml}
      </body>"""

    motors = "\n    ".join(   # 관절마다 모터, 노이즈로 1배 넘는 토크 허용 위해 ctrllimited 끔
        f'<motor name="m{i}" joint="j{i}" gear="{gear}" ctrllimited="false"/>'
        for i in range(n_joints))

    cam_h = total_length * 2.6   # 위에서 내려다보는 카메라 높이
    return f"""<mujoco model="planar_arm_n{n_joints}">
  <option timestep="{timestep}" integrator="implicitfast" gravity="0 0 0"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
  </visual>
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".93 .93 .93" rgb2=".85 .85 .85"
             width="256" height="256"/>
    <material name="grid" texture="grid" texrepeat="8 8"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <camera name="top" pos="0 0 {cam_h:.3f}" xyaxes="1 0 0 0 1 0" fovy="50"/>
    <geom name="floor" type="plane" pos="0 0 -0.05" size="{total_length*1.5:.3f} {total_length*1.5:.3f} .1"
          material="grid"/>
    <geom name="base" type="cylinder" pos="0 0 -0.02" size=".03 .02" rgba=".2 .2 .2 1"/>
    <site name="goal" pos="{goal[0]} {goal[1]} 0" size=".025" rgba="1 .2 .2 .5"/>
    {body_xml}
  </worldbody>
  <actuator>
    {motors}
  </actuator>
</mujoco>
"""


if __name__ == "__main__":   # 2/3/4관절 XML을 assets/에 저장하고 정보 출력
    import mujoco
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(here, "assets"), exist_ok=True)
    for n in (2, 3, 4):
        xml = make_arm_xml(n)
        path = os.path.join(here, "assets", f"arm_n{n}.xml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(xml)
        m = mujoco.MjModel.from_xml_path(path)   # 파일로 다시 읽어서 확인
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        tip = d.site("tip").xpos
        print(f"n={n}: 관절 {m.njnt}개, 모터 {m.nu}개, 전체 질량 {sum(m.body_mass):.3f} kg, "
              f"처음 팔 끝 위치 ({tip[0]:.3f}, {tip[1]:.3f}) → {os.path.relpath(path, here)}")
