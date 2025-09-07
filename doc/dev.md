# Dev

## 1.Extractor

### 1.1 传统文档解析工具

> 传统PDF解析工具，基于PDF页面元素，按照Block-line-span等层级进行结构化提取。
>
> 优点是对于内嵌的文本可以做到精确提取，缺点是无法处理扫描件，且数据清洗工作量比较大。
>
> **<u>暂不使用，跟扫描件统一走OCR处理，OCR准确率已经比较高了</u>**

- [ ] ~~数据清洗~~
  - [x] ~~振假名过滤：简单基于平均字号过滤~~
  - [x] ~~合并碎片化Block~~
  - [ ] ~~标题/页眉/页脚过滤~~
- [x] ~~提取图像~~
- [x] ~~Mupdf 提取非标准图像：效果很差~~
  
- [x] ~~标准图像：给的输入来看，占比较少~~
- [ ] ~~OCR数据融合~~



### 1.2 OCR模型

> **PDF文件特点：**
>
> PDF可以分为规范PDF和扫描件，规范化PDF有内嵌的文字、图像、矢量图，可以通过工具进行结构化的提取；扫描件通常只有一张图像，可能是手写文件等，清晰度、质量也相对较差。
>
> **方案设计**：
>
> 目前基于CV模型的OCR技术已经比较成熟，大部分情况下可以依靠整页OCR来提取文字和分割图像。
>
> OCR方案的优点：
>
> 1. 覆盖面广，适用于扫描件PDF
>
> 2. 基于**布局检测+文本OCR**方案，可以获取内容块的位置关系，聚合空间距离近的文本/图像信息；自动识别标题、页眉页脚等
>
> <img src="assets\image-20250901014755880.png" alt="image-20250901014755880" style="zoom:33%;" />
>
> 3. 可以提取矢量图、手绘等非标准图像，传统文档解析工具无法有效提取
>
> <img src="assets\image-20250831194320649.png" alt="image-20250831194320649" style="zoom: 33%;" />
>
> OCR方案的缺点：
>
> 1. 性能较差，处理海量文档时资源开销大、效率低
> 2. 部分精度丢失，例如0和O，内嵌文本抽取不会有这个问题
>
> 在日语教育文本抽取场景下，教材文档的数据量不大，没有复杂公式和精确数据场景，以上缺点可以接受，优先考虑OCR方案



- [x] 布局检测模型（[PP-StructureV3](https://www.paddleocr.ai/latest/version3.x/pipeline_usage/PP-StructureV3.html)）

- [x] OCR模型（[PP-OCRv5](https://www.paddleocr.ai/latest/version3.x/pipeline_usage/OCR.html)）

  > 支持多语种识别，适配日文和中文同时出现的文本

- [x] 结构化输出

  - [x] schema设计

    ```python
    class Page(BaseModel):
        index: int = Field(..., description="1-based page index")
        boxes: List[Box]
    
    class Box(BaseModel):
        cls_id: int
        label: str
        score: float
        coordinate: List[float]
        text: Optional[str] = None
        image_data: Optional[bytes] = None
    ```

  - [ ] 数据清洗

    - [x] 振假名过滤

      > 布局检测之后，box内部全部为平假名的小字

    - [ ] 页眉、页脚

  - [x] 例图分割

    - [x] base64编码存储
    - [ ] ~~文件路径存储~~



## 2.agent

> 调用文本生成大模型（目前使用qwen-flash），输入extractor的结果和提示词，输出题目抽取结果。



- [x] 分批输入

  > 一次性输入：token过大（示例PDF大概消耗8w个token），响应时间长、鲁棒性差，如果失败可能浪费token。
  >
  > 题目抽取不需要存储上下文和多轮对话。
  >
  > 优化空间：batch太小，重复的提示词会消耗token，目前一页一个batch

- [ ] 提示词工程

  - [ ] 坐标问题
  - [ ] 题目抽取优化
  - [ ] 知识点抽取优化

- [ ] 例图
