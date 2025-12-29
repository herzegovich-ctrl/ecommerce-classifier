#  E-commerce Product Categorization AI

Ovaj projekat je razvijen kao rešenje za automatsku klasifikaciju proizvoda u online trgovini. Koristi Mašinsko Učenje (NLP) da na osnovu naziva proizvoda automatski predloži odgovarajuću kategoriju.

##  Cilj
Smanjiti manuelni rad i greške prilikom unosa hiljada novih proizvoda dnevno automatizacijom dodele kategorija (npr. *Mobile Phones*, *Fridges*, *Washing Machines*).

##  Struktura projekta
* `IMLP4_TASK_03-products.csv` - Skup podataka (30k+ proizvoda).
* `product_analysis.ipynb` - Jupyter sveska za analizu podataka, Feature Engineering i poređenje modela.
* `train_model.py` - Skripta koja trenira i čuva finalni model (`.pkl`).
* `predict_category.py` - Interaktivna konzolna aplikacija za testiranje modela.

##  Kako pokrenuti projekat

### 1. Instalacija zavisnosti
Potrebno je imati instaliran Python i sledeće biblioteke:
```bash
pip install pandas scikit-learn matplotlib seaborn joblib