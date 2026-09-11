此目录应放真实固定岔路灯的独特灯架/背景模板，以及manifest.json。
manifest.json为数组，每项{id,image,lamp_bbox}。lamp_bbox是该模板原图像素框。
ORB提取特征时排除发光圆面，依靠固定灯架周边特征逐帧确认身份。
不得用纯红/绿圆图，不能把助教手持临时灯登记为固定灯。
模板格式详见工程README.md，示例坐标不能当现场实测。
