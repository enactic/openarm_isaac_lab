# Training and playback

After [installation](../README.md#installation), choose a registered environment from the [task list](../README.md#tasks). Training and playback use the same task ID.

## Train a policy

Select the physics backend with the `physics=` preset. Choose one backend for the bimanual Reach run with RSL-RL.

```bash
isaaclab train --rl_library rsl_rl --task Isaac-Reach-OpenArm-V2-Bi-v0 --num_envs 64 physics=isaacsim_physx
isaaclab train --rl_library rsl_rl --task Isaac-Reach-OpenArm-V2-Bi-v0 --num_envs 64 physics=newton_mjwarp
```

The robot spawner selects the corresponding USD variant for each instance. The V1 unimanual tasks disable robot self-collision in both PhysX and Newton. Bimanual PhysX tasks enable self-collision and respect the asset’s pair exclusions. Cell tasks enable contact with the workstation tabletop and enclosure on both backends. Append `env.scene.robot.spawn.workstation_collisions=false` to the command to disable workstation collisions for an experiment.

## RL libraries

| Tasks | Supplied configurations |
| --- | --- |
| Reach, cube lift and drawer opening | RSL-RL, RL-Games and skrl |
| Two-handed tray lift and ball handover | RSL-RL |

RSL-RL is included in the default installation. For RL-Games or skrl, add `--extra rl-games` or `--extra skrl` to the Isaac Lab `uv sync` command during [installation](../README.md#installation). Select `--rl_library rl_games` or `--rl_library skrl` when starting the task.

## Play a checkpoint

Use the task ID, RL library and backend from the training run. Replace `/path/to/model.pt` with your saved RSL-RL checkpoint.

```bash
isaaclab play --rl_library rsl_rl --task Isaac-Reach-OpenArm-V2-Bi-v0 --num_envs 4 --checkpoint /path/to/model.pt --viz kit physics=isaacsim_physx
```

The default playback configuration caps the scene at 50 environments and disables observation noise. Add `--train_env_cfg` to use the training environment configuration during playback.

The Cell viewer starts at the rear. To open the [front operator view](examples.md#cell-front-view) during playback, set `env.scene.robot.spawn.hide_walls_from_camera=true`.

```bash
isaaclab play --rl_library rsl_rl --task Isaac-Lift-Tray-OpenArm-V2-Cell-v0 --num_envs 4 --checkpoint /path/to/model.pt --viz kit physics=isaacsim_physx env.scene.robot.spawn.hide_walls_from_camera=true
```
