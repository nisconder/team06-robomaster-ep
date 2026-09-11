# 06 队 RoboMaster EP

全套任务源码与组员协作仓库。使用原装 EP（含前向 ToF）、Wi-Fi AP 直连，默认沿蓝线巡线，识别两侧的 S1 标签 1–5，遇助教临时放入的圆形红灯停车，确认撤灯后恢复。

组员先阅读 [协作与提交说明](CONTRIBUTING.md)、[接口补充约定](docs/接口补充约定.md) 和 [接口文档 v1.1](docs/RoboMaster_EP接口文档_v1.1.docx)。当前功能的验证范围和已知缺陷见 [测试状态](docs/TEST_STATUS.md)。

## 获取并运行

```powershell
git clone https://github.com/nisconder/team06-robomaster-ep.git
cd team06-robomaster-ep
```

在编辑器选择已经安装 RoboMaster SDK 的课程 Python 3.8 解释器，打开 `main.py` 点击运行即可启动全套。终端执行前也要确认 `python` 指向同一个环境：

```powershell
python --version
python -c "import sys, robomaster, cv2, numpy; print(sys.executable)"
```

依赖清单在 `requirements-robot-py38.txt`，仅需要离线视觉功能时参考 `requirements.txt`。本版本在现有课程 Python 3.8 环境验证；尚未验证从空环境安装整套 SDK。不要把终端中其他版本的 Python 当作课程解释器。

机器人上电后，电脑连接机器人 Wi-Fi，同时只运行一份机器人程序。可以离线实测，退出后再恢复互联网，不需要同时连接聊天软件。

| 入口 | 行为 | 停止方式 |
|---|---|---|
| `python main.py` 或编辑器运行 `main.py` | 自动检查设备，通过后开始全套任务 | 启动预览窗口 Q / Esc；任务运行时终端 Ctrl+C |
| `python member_test.py` | 原地预览共享图像、红灯状态和 ToF 原值，底盘与云台保持零动作 | 视频窗口 Q / Esc，或 Ctrl+C |
| `python member_test.py --config member_test.json --drive --speed 0.05 --distance 0.6 --duration 120` | 先运行上一行生成配置，再执行本行低速直行测试；初始暂停，窗口空格开始或暂停 | 同上 |

`main.py` 检查通过后自动开始，没有空格解锁步骤。保留整个仓库，不能只复制一个入口文件。首次直接运行会生成自己的 `course.json` 或 `member_test.json`；已有文件不会覆盖。这两个个人配置不提交 Git，默认值和示例配置随源码共享。

## 启动检查与当前规则

- 不需要提前填写路线、障碍位置、标签顺序或岔路答案。配置用于速度、阈值、控制增益和硬件适配。
- 原装配置从真实连续回调确认前向 ToF 通道，同时检查相机新帧、底盘位置与速度、云台反馈及停稳状态。
- ToF 有新鲜反馈但没有有效距离时，保持连接、显示图像与原值并原地等待。连续有效测量和其他设备检查通过后才启动；65534、全零、过期值都不代表道路畅通。缺少通信或其他设备故障仍会终止启动。
- 合格标签出现后先停稳，再瞄准、同帧复核、保存；收到保存成功回执后恢复行驶视角、重新接线并继续巡线。同一 ID 不重复完成。
- 临时红灯优先暂停当前任务；默认确认红灯撤走后恢复，不要求出现绿灯。原地等待期间不能转开相机假装红灯消失。
- 今年的终点规则尚未确认，默认不会把黄线或拍完五个标签自动当作考试完成；实测可用 Ctrl+C 结束。

## 模块与修改边界

| 范围 | 主要文件 |
|---|---|
| 图像采集与临时红灯停车 | `media_service.py`、`traffic_light.py`、`member_test.py` |
| 标签识别、瞄准与截图 | `marker_task.py`、`team_vision/vision_core.py`、`team_vision/vision_tag_templates/` |
| 巡线与断线恢复 | `line_follow.py`、`line_recovery.py` |
| 绕障与地面判断 | `obstacle_task.py`、`ground_vision.py` |
| 岔路选灯与避堵 | `branch_task.py`、`fixed_lights.py`、`ground_vision.py` |
| 统筹及公共接口 | `main.py`、`contracts.py`、`config.py`、`robot_io.py`、启动检查模块 |

组员在负责模块中优化算法，保留现有方法签名、数据结构、暂停恢复流程和中文边界注释。相机由 `MediaService` 统一读取，底盘和云台由总控经 `RobotIO` 统一控制。`team_vision/vision_final.py` 是独立演示入口；总控复用的是 `vision_core.py`，不能把独立程序的连接与控制循环直接塞进总控。

## 离线验证

在仓库根目录执行以下命令；都不会连接机器人：

```powershell
python main.py --check
python -m unittest discover -s tests -q
python main.py --demo
```

`--check` 单独使用检查源码默认配置；若要检查已经生成或修改的个人参数，执行 `python main.py --config course.json --check`，同样不会连接机器人。

当前基线是 **359 项测试：358 项通过，1 项已知预期失败**。红圆与 S1 标签红边相切时仍可能漏检；完整说明见 [测试状态](docs/TEST_STATUS.md)。离线测试和合成演示不能证明实车整场通关。

## 提交方式

仓库为公开仓库。没有写权限的组员先 Fork，在自己的功能分支修改，再向本仓库 `main` 提交 Pull Request；有写权限也使用分支与 PR，由统筹合并。提交负责模块、相关测试和参数说明，填写仓库提供的 PR 模板。具体步骤见 [CONTRIBUTING.md](CONTRIBUTING.md)。

运行目录、照片录像、个人配置、虚拟环境、编辑器设置和历史备份不进入仓库。必要的小型测试素材与实测说明可以随 PR 提交。第三方与组员代码来源说明见 [NOTICE.md](NOTICE.md)。
