import matplotlib 
matplotlib.use("Agg")  # save PNG files without opening a plot window. 

import matplotlib.pyplot as plt 
import pandas as pd

from config import RESULTS 

def main():
    data = pd.read_csv(RESULTS / "heldout_mlp_b_predictions.csv")
    top5 = data.nlargest(5, "absolute_error_mpg") 
    plots = [
        ("actual_mpg", "predicted_mpg", "Actual MPG", "Predicted MPG", "mlp_b_actual_vs_predicted.png"),
        ("predicted_mpg", "residual_mpg", "Predicted MPG", "Actual minus predicted (MPG)", "mlp_b_residuals.png"),
        ] 
    for x, y, xlabel, ylabel, filename in plots:
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        
        ax.scatter(data[x], data[y], s=12, alpha=0.18, color="#216482", linewidths=0)
        ax.scatter(top5[x], top5[y], s=60, facecolors="none", edgecolors="#b43e18", linewidths=1.5, label="Five largest absolute errors", zorder=3) 
        
        if y == "predicted_mpg":
            low = min(data[x].min(), data[y].min()) - 1
            high = max(data[x].max(), data[y].max()) + 1
            ax.plot([low, high], [low, high], "--", color="0.35", label="Perfect prediction") 
            ax.set(xlim=(low, high), ylim=(low, high), aspect="equal") 
        
        else:
            ax.axhline(0, linestyle="--", color="0.35", label="Zero residual")
        ax.set(xlabel=xlabel, ylabel=ylabel, title=f"MLP B on {len(data):,} held-out vehicles") 
        ax.legend(frameon=False) 
        output = RESULTS / filename 
        fig.savefig(output, dpi=180) 
        plt.close(fig) 
        print(f"Saved: {output}")
        
if __name__ == "__main__":
    main()