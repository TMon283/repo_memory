# Phân tích cảm xúc và khía cạnh đánh giá sản phẩm

Dữ liệu: [UIT-ViSFD](https://github.com/LuongPhan/UIT-ViSFD) (chỉ dùng cho nghiên cứu, không kèm trong repo).

```bash
pip install -r requirements.txt
git clone https://github.com/LuongPhan/UIT-ViSFD.git data && unzip data/UIT-ViSFD.zip -d data/csv

python baseline.py data/csv          # Naive Bayes, XGBoost -> results.json, baseline.joblib

mkdir -p runs && cd runs             # transformer, nên có GPU
export PYTHONPATH=..
python ../transformer.py ../data/csv google-bert/bert-base-multilingual-cased aspect
python ../transformer.py ../data/csv google-bert/bert-base-multilingual-cased sentiment
python ../transformer.py ../data/csv FacebookAI/xlm-roberta-base aspect
python ../transformer.py ../data/csv FacebookAI/xlm-roberta-base sentiment
cd ..

python build_docs.py                 # điền templates/*.docx -> ../reports/
```

Trọng số mô hình không nằm trong repo (quá lớn cho git); chạy lại các lệnh trên để tạo.
