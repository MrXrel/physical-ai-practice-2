"""Render synchronized MuJoCo replays of the first evaluation episode."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
from matplotlib.font_manager import findfont, FontProperties
import mujoco as mj
from mujoco_playground import registry
from experiment import ROOT, EXPERIMENTS
from runtime import local_assets
local_assets()

LABELS = ["Исходная модель", "500 итераций", "Вес цели 40",
          "Вес исходной позы 30", "Без награды за сближение"]
COLORS = ["#80B9FF", "#D1ABFF", "#50E3C2", "#FFC773", "#FFA7AA"]
W, H = 480, 320


def font(size, bold=False):
    return ImageFont.truetype(findfont(FontProperties(family="DejaVu Sans",
                              weight="bold" if bold else "normal")), size)


def video(folder, dst):
    records = [dict(np.load(folder / name / "seed42.npz")) for name in EXPERIMENTS]
    assert all(np.array_equal(row["target"], records[0]["target"]) for row in records)
    model = registry.load("PandaPickCube").mj_model
    model.vis.quality.shadowsize = 1024
    model.vis.quality.offsamples = 4
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.lookat[:] = [.46, 0, .30]
    camera.azimuth, camera.elevation, camera.distance = 115, -18, 1.26
    data = mj.MjData(model)
    header, title, normal, number = font(28, True), font(19, True), font(17), font(24, True)
    stream = imageio_ffmpeg.write_frames(str(dst), (1536, 912), fps=10, codec="libx264",
                        quality=8, output_params=["-movflags", "+faststart"], macro_block_size=1)
    stream.send(None)
    try:
        with mj.Renderer(model, height=H, width=W) as renderer:
            for t in range(0, 151, 2):
                canvas = Image.new("RGB", (1536, 912), "#0C1B2A")
                draw = ImageDraw.Draw(canvas)
                draw.text((28,20), "Перенос куба", fill="white", font=header)
                draw.text((322,29), "PandaPickCube     /     seed 42     /     замедление в 2,5 раза",
                          font=normal, fill="#BAD0DD")
                draw.text((1504,24), f"Шаг {t} из 150", font=number, fill="white", anchor="ra")
                draw.rounded_rectangle((28,63,1506,68), 2, fill="#36465C")
                draw.rounded_rectangle((28,63,28+int(1478*t/150),68), 2, fill="#6CDBCE")
                for i,rec in enumerate(records):
                    x, y = 28+500*(i%3), 91+400*(i//3)
                    frame = min(t,len(rec["qpos"])-1)
                    data.qpos[:], data.qvel[:] = rec["qpos"][frame], rec["qvel"][frame]
                    data.mocap_pos[0] = rec["target"]
                    data.mocap_quat[0] = [1,0,0,0]
                    mj.mj_forward(model,data)
                    renderer.update_scene(data,camera=camera)
                    canvas.paste(Image.fromarray(renderer.render()),(x,y+39))
                    draw.rounded_rectangle((x,y+2,x+7,y+24),3,fill=COLORS[i])
                    draw.text((x+18,y), LABELS[i], font=title, fill="white")
                    if frame<t:
                        draw.text((x+W,y+2), "конец", font=normal, fill="#FDC68C",anchor="ra")
                    err = np.linalg.norm(data.qpos[9:12]-rec["target"])*100
                    row_y = 572+i*43
                    draw.text((1032,row_y),LABELS[i],font=normal,fill=COLORS[i])
                    draw.text((1486,row_y-3), f"{err:.1f}".replace(".",","),
                              font=number,fill="white",anchor="ra")
                draw.text((1032,505),"Расстояние от куба до цели, см",font=title,fill="white")
                draw.line((1032,548,1486,548),fill="#3A566C",width=1)
                draw.line((1032,790,1486,790),fill="#3A566C",width=1)
                draw.text((1032,808),"Успех — меньше 5 см в конце эпизода.", font=normal, fill="#CFDFEB")
                draw.text((1032,839),"Зелёный куб и красная цель одинаковы для всех.",font=normal,fill="#CFDFEB")
                payload = canvas.tobytes()
                for _ in range(16 if t==150 else 1):
                    stream.send(payload)
    finally:
        stream.close()


if __name__ == "__main__":
    video(ROOT/"logs", ROOT/"comparison.mp4")
