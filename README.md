# Quick start

```shell
# install PDF-Extract-Kit
cd third_party/PDF-Extract-Kit-main
pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='opendatalab/pdf-extract-kit-1.0', local_dir='./', max_workers=20)"

# Install editable
cd ../../
pip install -e .

# Run CLI
geekaca extract-questions data/Y_L12_cn.pdf --out data/outputs/questions.jsonl
geekaca extract-knowledge data/Y_L12_cn.pdf --out data/outputs/knowledge.jsonl
```

