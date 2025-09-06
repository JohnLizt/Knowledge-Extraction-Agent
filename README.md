# Quick start

```shell
# install paddlepaddle
# pip install paddlepaddle==3.0.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
python -m pip install paddlepaddle-gpu==3.0.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
python -m pip install "paddleocr[all]"

# Install editable
cd ../../
pip install -e .

# Run CLI
geekaca extract-questions data/Y_L12_cn.pdf --out data/outputs/questions.jsonl
geekaca extract-knowledge data/Y_L12_cn.pdf --out data/outputs/knowledge.jsonl
```

＃ 开发文档
doc/dev.md
