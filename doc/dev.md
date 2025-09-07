

# 1. Extractor

## 1.1 传统文档解析工具

> 传统PDF解析工具，基于PDF页面元素，按照Block-line-span等层级进行结构化提取。
>
> 优点：对于内嵌的文本和特殊符号可以做到精确提取，存储字体字号信息，便于解析
>
> 缺点：无法处理扫描件；文本碎片化比较严重，去重合并排序等工作量比较大。
>
> **<u>暂不使用，跟扫描件统一走OCR处理，OCR准确率已经比较高了</u>**

- [ ] ~~数据清洗~~
  - [x] ~~振假名过滤：简单基于平均字号过滤~~
  - [x] ~~合并碎片化Block~~
  - [ ] ~~标题/页眉/页脚过滤~~
- [x] ~~提取图像~~
- [x] ~~Mupdf 提取非标准图像：效果很差~~
  
- [x] ~~标准图像：给的输入来看，占比较少，而且有大量重复~~
- [ ] ~~OCR数据融合~~



## 1.2 OCR模型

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
> 2. 基于**<u>布局检测+文本OCR</u>**方案，可以自动聚合空间距离近的文本块、识别标题、页眉页脚等，为文本块赋予空间逻辑关系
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
> 2. 大部分情况无法获取字体字号等样式信息
> 3. 部分精度丢失，例如0和O
>
> 在日语教育文本抽取场景下，教材文档的数据量不大，没有复杂公式和精确数据场景，因此优先考虑OCR方案



- [x] 布局检测模型（[PP-StructureV3](https://www.paddleocr.ai/latest/version3.x/pipeline_usage/PP-StructureV3.html)）

- [x] OCR模型（[PP-OCRv5](https://www.paddleocr.ai/latest/version3.x/pipeline_usage/OCR.html)）

  > 支持多语种识别，适配日文和中文同时出现的文本
  >
  > **<u>日语识别精度一般</u>**，例如すっぱい识别成すつぱい。可以考虑更换模型或下推到agent层解决
  >
  > **<u>默认权重无法识别下划线</u>**，对于填空题的抽取有较大影响；实测手动复制PDF文本，日文的下划线无法提取，中文可以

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

  - [x] 数据清洗

    - [x] 振假名过滤

      > 振假名注音会对抽取结果产生较大的噪声
      >
      > 布局检测之后，box内全部为平假名的小号文本可以判断为振假名

    - [x] 过滤页眉、页脚

    - [x] 文本块排序

      > 按空间布局排序，实测对大模型输出有较大的影响

  - [x] 分割图像

    - [x] base64编码存储
    - [ ] ~~文件路径存储~~



# 2. agent

> 调用文本生成模型（目前使用qwen-flash），输入extractor的结果和提示词，输出抽取结果。
>
> 题目抽取不需要存储上下文和进行多轮对话。



- [x] 分 batch 输入

  > 一次性输入：token过大（示例PDF大概消耗8w个token），响应时间长、鲁棒性差，如果失败可能浪费token。
  >
  > 目前每页一个batch输入，batch太小，提示词重复输入也会浪费token;



## 题目抽取

- [ ] 提示词工程

  - [x] json结构化输出

    ```markdown
    请返回一个JSON数组，每个json对象包含以下字段：
    1. **stem**: string类型；表示题目要求学习者做什么；必须是日文；必须从文档中抽取
    2. **description**: string 类型；是对stem的解释；必须是中文；必须从文档中抽取
    3. **blank setences**: List[str] 类型 或 null；是有空白的需要做填空的句子列表；用来做填空题训练；必须从文档中抽取
    4. **options**: List[str] 类型 或 null，是选项列表；用来做判断题和选择题训练；必须从文档中抽取
    5. **answer**: string类型，是对stem的直接回答，或者对blank setences的填空结果，或者对options的选择结果；优先在文档中查找答案，实在找不到时，需要你来提供答案；如果题干中有听力相关内容，可以回答"这是一个听力题"
    6. **explanation**: string类型 或 null，对提供的答案的解释、
    ```

  - [ ] 增加示例

    > 输入很长的时候，怎么写例子

- [ ] 文本块间关系理解

  > 输入是一个box列表，每个box对应一块文本，导致大模型对文本块间关系理解效果不好，比如填空题的题干和材料比较分散。
  >
  > 尝试去掉box的概念

- [ ] 多模态支持

  > <img src="assets\image-20250907231935493.png" alt="image-20250907231935493" style="zoom:33%;" />





## 知识点抽取
