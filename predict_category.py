import joblib
import re
import warnings

# Ignorisanje warninga za čistiji ispis
warnings.filterwarnings("ignore")

MODEL_PATH = 'model_pipeline.pkl'

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

def main():
    print(" Učitavanje modela...")
    try:
        model = joblib.load(MODEL_PATH)
        print("✅ Model uspešno učitan!")
    except FileNotFoundError:
        print("❌ Greška: Model nije pronađen. Prvo pokreni 'train_model.py'.")
        return

    print("\n" + "="*50)
    print(" AI KATEGORIZATOR PROIZVODA")
    print("Unesi naziv proizvoda da dobiješ kategoriju.")
    print("Ukucaj 'exit' ili 'kraj' za izlaz.")
    print("="*50 + "\n")

    while True:
        user_input = input("Naziv proizvoda: ")
        
        if user_input.lower() in ['exit', 'kraj', 'quit']:
            print("Pozdrav! 👋")
            break
        
        if not user_input.strip():
            continue
            
        # Priprema unosa (isto kao kod treninga)
        cleaned_input = clean_text(user_input)
        
        # Predikcija
        prediction = model.predict([cleaned_input])[0]
        
        # Opciono: Možemo izvući i verovatnoću ako koristimo model koji to podržava (SVC mora imati probability=True)
        # Ali za LinearSVC standardno dobijamo samo klasu.
        
        print(f" Preporučena kategorija: \033[1m{prediction}\033[0m\n")

if __name__ == "__main__":
    main()