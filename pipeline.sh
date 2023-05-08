echo "Parse html files"
python3 parse_html.py --unzip --merge

echo "Extract names with NER"
python3 NER.py

echo "Cleaning names"
python3 clean_data.py --merge

echo "Reduce dataset size"
python3 reduce_dataset.py