import argparse
from src.data_loader import load_dataset
from src.modeling import run_experiment

parser = argparse.ArgumentParser(description="Treina e avalia modelos para classificação dos rótulos empresariais.")
parser.add_argument("--data", default="data/dataset.csv")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

df = load_dataset(args.data)
results = run_experiment(df, seed=args.seed)
print("Experimento concluído. Métricas do conjunto de teste:")
for name, metrics in results["results"].items():
    print(f"{name}: Recall={metrics['recall']:.4f} | F1={metrics['f1']:.4f} | PR-AUC={metrics['pr_auc']:.4f}")
print("Resultados salvos em models/results.json")
