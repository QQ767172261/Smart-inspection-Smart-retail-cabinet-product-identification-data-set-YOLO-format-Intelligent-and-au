【智能零售柜商品识别数据集】113分类，可做物联网等比赛使用。 图片共5589张，赠送3个常用小脚本。数据集按7：2：1分配。其中 训练集3912张图片，测试集1118张图片，验证集559张图片。数据集介绍：利用计算机视觉领域精准地对顾客购买的商品进行智能化、自动化的价格结算。当顾客将自己选购的商品放置在制定区域的时候，一个理想的智能零售结算系统应当能够精准地识别每一个商品，并且能够返回完整地购物清单及顾客应付的实际商品总价格。所有图像样张均YOLO下的txt标注。拿到代码可以直接训练。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d98424bcc5cc451082530953dc3d9887.png)

下面是yolov8n跑出的结果，map50精度高达98.1，适合相关比赛类使用。yolov11n的mAP达到97.8！
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/26ad55c1f3fe4459a78f403bdac130ae.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/27dac5bc732f402fb3441ea070788693.png)

# 智能零售柜商品识别YOLO数据集
## 一、数据集基础信息表
| 项目 | 详细说明 |
| ---- | ---- |
| 数据集名称 | 智能零售柜商品识别数据集 |
| 任务类型 | 目标检测（YOLO系列） |
| 分类数量 | 113类零售商品 |
| 总图片数量 | 5589张 |
| 数据划分比例 | 7:2:1 |
| 训练集 | 3912张 |
| 测试集 | 1118张 |
| 验证集 | 559张 |
| 标注格式 | YOLO标准txt标签格式 |
| 配套资源 | 完整数据集 + 3个常用脚本 + 训练完成模型权重 |
| 模型精度 | YOLOv8n mAP@0.5=98.1%，YOLOv11n mAP@0.5=97.8% |
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/830dc393560f4fb8ad80ac59371f694a.png)

## 二、数据集配置文件 `retail_goods.yaml`
```yaml
train: ./images/train
val: ./images/val
test: ./images/test

nc: 113
names:
  0: class_0
  1: class_1
  ...
  112: class_112
```

## 三、目录结构
```
retail_goods/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
├── scripts/           # 3个常用小脚本
├── weights/           # 训练好的模型权重
└── retail_goods.yaml  # 数据集配置文件
```

## 四、YOLOv8 训练代码
```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO("yolov8n.pt")

# 启动训练
model.train(
    data="retail_goods.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,
    patience=15,
    project="retail_goods_detect",
    name="yolov8_retail",
    save=True
)

# 模型验证评估
model.val()
```

## 五、YOLOv11 训练代码
```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO("yolov11n.pt")

# 启动训练
model.train(
    data="retail_goods.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,
    patience=15,
    project="retail_goods_detect",
    name="yolov11_retail",
    save=True
)

# 模型验证评估
model.val()
```

## 六、单图推理测试代码
```python
from ultralytics import YOLO
import cv2

# 加载训练完成的最优模型
model = YOLO("./weights/best.pt")

# 图片检测
img_path = "test.jpg"
results = model(img_path, conf=0.25)
det_img = results[0].plot()

cv2.imwrite("detect_result.jpg", det_img)
cv2.imshow("商品识别结果", det_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

## 七、环境安装命令
```bash
pip install ultralytics torch opencv-python
```

## 八、项目适用场景
1. 智能零售柜、无人超市商品自动结算系统开发
2. 物联网、嵌入式设备商品识别算法比赛
3. 深度学习目标检测课程设计、毕业设计、科研实验
4. 工业视觉零售商品计数、库存管理相关项目落地
