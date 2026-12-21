# BJD Touch Studio AI

### 用途

实现了摸鱼时远程我 cos 摄像头的电脑，隔空摸我的 bjd。可以捏捏拍拍摸摸头。

### 说明

* 全程本地离线运行，不联网，不上传画面，也不自动录屏截图。
* 自动识别画面里的人形和二次元脸（支持多只），可以在列表里绑定名字。
* 识别框、骨架、抠图轮廓默认都关着，需要看的话右侧自己勾。
* 识别模型组合：`YOLO11s-seg`（分割轮廓）+ `YOLO11s-pose`（17 关键点）+ `anime_face_yolov8` / `lbpcascade_animeface`（二次元脸）。
* 互动：
  * 鼠标划过头顶：摸头（歪头/点头）
  * 点击：拍头 / 拍肩
  * 按住拖拽脸颊：捏脸（限制幅度，锁定五官位置）
* 娃娃档案只存在本地 `dolls_data/`，已加入 `.gitignore`，界面里可以随时删除或清空。

### 运行

```bash
pip install -r requirements.txt
python download_models.py
python app.py
```

Windows 下也可以直接双击 `启动AI版.bat`。

不想开摄像头可以运行：

```bash
python app.py --demo
```

### 待优化

* 侧脸和大角度下的识别稳定性
* 抠图边缘和发丝细节
* 捏脸/摸头手感继续微调

## 许可证

[MIT + NO CLAUDE（MITNC-1.0）](LICENSE)

本许可仅适用于 Yamabuki-Kirio 有权授权的原创代码。第三方代码、素材、模型及其他贡献者的内容仍按各自原有条款处理。
