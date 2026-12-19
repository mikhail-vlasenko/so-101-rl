"""Check HiWonder sampling, segmentation supervision and held frames on CUDA."""
import json
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import pytest
import torch
import warp as wp

from src.eval import saved_config
from src.train import Segmentation, policy, policy_rgb, setup, train
from src.lift_env import LiftEnv, config
from src.desk import add_props
from src.table import lift_scene


def test_raised_objects_are_visual_only():
    cfg = config(["lift.worlds=64", "lift.bank_size=256", "lift.latency.enabled=true",
                  "lift.hiwonder.enabled=true", "lift.hiwonder.raised_probability=1"])
    setup(cfg.lift.seed)
    env = LiftEnv(cfg)
    env.reset()
    ids = env.desk.props.ids
    for data in (env.d, env.latency.camera):
        torch.testing.assert_close(wp.to_torch(data.geom_xpos)[:, ids],
                                   wp.to_torch(env.d.geom_xpos)[:, ids])
    assert (env.model.geom_contype[ids] == 0).all()
    assert (env.model.geom_conaffinity[ids] == 0).all()
    cfg.lift.hiwonder.enabled = False
    scene = lift_scene(cfg.lift)
    add_props(scene, visible=False)
    teacher = LiftEnv(cfg, scene=scene)
    assert env.obj == teacher.obj and env.workspace.layers == teacher.workspace.layers
    student = env.rendered.clone()
    clean = teacher.paired_frame(env)
    wp.to_torch(env.d.geom_xpos)[:, ids, 2] = -1.
    env.render()
    assert (student-env.rendered).abs().mean() > 0.001
    torch.testing.assert_close(teacher.paired_frame(env), clean, atol=0, rtol=0)


def test_masks_and_gradients():
    cfg = config(["lift.worlds=64", "lift.bank_size=256", "lift.hiwonder.enabled=true",
                  "lift.latency.enabled=true", "lift.latency.drop_probability=1",
                  "lift.dr.scale=1", "lift.alignment=true", "lift.hiwonder.wood_probability=1",
                  "lift.hiwonder.decoy_probability=1"])
    setup(cfg.lift.seed)
    env = LiftEnv(cfg)
    env.reset()
    desk = env.desk
    assert math.degrees(desk.half_angle)*2 == pytest.approx(70.3125)
    assert (desk.params[:, 2] > desk.params[:, 3]).all()
    assert torch.equal(desk.params[:, 13] == 4, desk.params[:, 7] == 1)
    desk.lens(1.)
    theta = torch.acos(-desk.rays[..., 2])
    torch.testing.assert_close(theta, desk.grid.norm(dim=-1)*desk.half_angle, atol=1e-5, rtol=1e-5)
    env.render()
    env.capture_image()
    torch.testing.assert_close(desk.tiled.norm(dim=1), torch.ones_like(desk.tiled[:, 0]))
    assert desk.rgba[:, desk.foam, 0].std() > .02
    assert (desk.params[:, 5] == 0).any() and (desk.params[:, 5] > 0).any()
    assert desk.labels[:, 1].sum() > 0
    assert desk.labels.sum(1).max() <= 1
    seg = env.workspace.sponge_pixels(env).sum(1)
    torch.testing.assert_close(desk.labels[:, 0].sum((1, 2))*4*desk.cfg.samples**2, seg.float())
    labels = desk.labels.clone()
    rgb = env.rgb.clone()
    env.step(torch.ones_like(env.actions))
    torch.testing.assert_close(env.rgb, rgb, atol=0, rtol=0)
    torch.testing.assert_close(desk.labels, labels, atol=0, rtol=0)
    env.render()
    env.capture_image()
    assert not torch.equal(desk.labels, labels)
    net = policy(env)
    aux = Segmentation(net).cuda()
    aux.loss(net, rgb, labels).backward()
    for conv in [net.image[0], net.correction.encoder[0], aux.decoder[0]]:
        assert conv.weight.grad.norm() > 0
    assert net.actor[0].weight.grad is None
    assert net.critic[0].weight.grad is None
    assert not any("decoder" in key for key in net.state_dict())
    # One change to a fixed scene must affect both direct and captured renders.
    desk.params[:, 7] = 1
    desk.params[:, 10:13:2] = 0
    desk.params[:, 5] = 0
    desk.params[:, :2] = 2
    env.render()
    first = env.rendered.clone()
    desk.params[:, 13] = 0
    env.render()
    assert (first-env.rendered).abs().mean() > 0.001
    desk.params[:, 13] = 1
    env.render()
    assert (first-env.rendered).abs().mean() > 0.01
    env.step(torch.zeros_like(env.actions))
    captured = env.rendered.clone()
    env._render_geometry(env.latency.camera)
    desk.expose(env, None)
    torch.testing.assert_close(env.rendered, captured)
    assert env.rc.render_seg.numpy().all()


def test_paired_mask_training(tmp_path):
    cfg = config(["lift.worlds=32", "lift.bank_size=256", "lift.horizon=8",
                  "lift.ppo.batch=128", "lift.ppo.epochs=1", "lift.updates=1",
                  "lift.latency.enabled=true", "lift.dr.scale=1", "lift.alignment=true",
                  "lift.checker.transfer_batches=1", "lift.hiwonder.transfer_masks=true",
                  "lift.hiwonder.raised_probability=0.6"])
    setup(cfg.lift.seed)
    net = policy(LiftEnv(cfg))
    cfg.lift.init_checkpoint = str(tmp_path/"mounted.pt")
    torch.save(net.state_dict(), cfg.lift.init_checkpoint)
    cfg.lift.hiwonder.enabled = True
    cfg.lift.hiwonder.teacher = cfg.lift.init_checkpoint
    out = tmp_path/"adapted"
    train(out, cfg)
    assert json.loads((out/"train.jsonl").read_text())["segmentation_loss"] > 0
    adapted = torch.load(out/"initial.pt", weights_only=True)
    assert not torch.equal(net.image[0].weight, adapted["image.0.weight"])
    net.load_state_dict(torch.load(out/"final.pt", weights_only=True))
    Segmentation(net).load_state_dict(torch.load(out/"segmentation.pt", weights_only=True))


@pytest.mark.skipif("WRIST_MASK_RUN" not in os.environ, reason="requires trained decoder")
@torch.no_grad()
def test_decoder():
    run = Path(os.environ["WRIST_MASK_RUN"])
    cfg = saved_config(run)
    cfg.lift.eval_seed = 78181
    setup(cfg.lift.eval_seed)
    env = LiftEnv(cfg, evaluation=True)
    env.noise_model.generator.manual_seed(cfg.lift.eval_seed)
    env.latency.seed(cfg.lift.eval_seed)
    env.reset()
    net = policy(env).eval()
    net.load_state_dict(torch.load(run/"final.pt", weights_only=True))
    aux = Segmentation(net).cuda().eval()
    aux.load_state_dict(torch.load(run/"segmentation.pt", weights_only=True))
    axes = (0, 2, 3)
    y = env.desk.labels >= 0.5
    logits = aux(net, env.rgb)
    pred = logits > 0
    iou = (pred & y).sum(axes)/(pred | y).sum(axes)
    print("reset IoU, sponge and jaws", iou.tolist())
    assert torch.isfinite(iou).all()
    summary = dict(seed=cfg.lift.eval_seed, n=env.n, sponge_iou=iou[0].item(), jaws_iou=iou[1].item())
    (run/"masks.json").write_text(json.dumps(summary, indent=2)+"\n")
    palette = env.rgb.new_tensor([[1., .78, .12], [.16, .79, .98]])
    sheet = Image.new("RGB", (192+8*96, 300), "#121b25")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    for row, (name, pixels) in enumerate([
        ("Policy RGB", policy_rgb(env.rgb[:8], cfg.lift.input_mode)),
        ("Simulator labels", env.desk.labels[:8].permute(0, 2, 3, 1) @ palette),
        ("Predicted masks", logits[:8].sigmoid().permute(0, 2, 3, 1) @ palette),
    ]):
        draw.text((10, 100*row+36), name, fill="white", font=font)
        for col, frame in enumerate((255*pixels.clamp(0, 1)).round().byte().cpu().numpy()):
            tile = Image.fromarray(frame).resize((96, 96), Image.Resampling.NEAREST)
            sheet.paste(tile, (192+96*col, 100*row))
    sheet.save(run/"masks.png")
