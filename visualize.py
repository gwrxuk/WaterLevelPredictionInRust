#!/usr/bin/env python3
"""
Simple visualization script for water level prediction data
Run this script after generating plot_data.csv from the Rust program
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def main():
    try:
        # Load data
        data = pd.read_csv('plot_data.csv')
        print(f"Loaded {len(data)} samples")
        
        # Create plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Predictions vs Actual
        axes[0, 0].scatter(data['actual_water_level'], data['predicted_water_level'], alpha=0.7)
        min_val = min(data['actual_water_level'].min(), data['predicted_water_level'].min())
        max_val = max(data['actual_water_level'].max(), data['predicted_water_level'].max())
        axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect prediction')
        axes[0, 0].set_xlabel('Actual Water Level')
        axes[0, 0].set_ylabel('Predicted Water Level')
        axes[0, 0].set_title('Predictions vs Actual')
        axes[0, 0].legend()
        
        # 2. Residuals
        axes[0, 1].scatter(data['sample_index'], data['residual'], alpha=0.7)
        axes[0, 1].axhline(y=0, color='r', linestyle='--')
        axes[0, 1].set_xlabel('Sample Index')
        axes[0, 1].set_ylabel('Residuals')
        axes[0, 1].set_title('Residual Analysis')
        
        # 3. Feature vs Target
        axes[1, 0].scatter(data['rainfall'], data['actual_water_level'], alpha=0.7)
        axes[1, 0].set_xlabel('Rainfall')
        axes[1, 0].set_ylabel('Water Level')
        axes[1, 0].set_title('Rainfall vs Water Level')
        
        # 4. Temperature vs Target
        axes[1, 1].scatter(data['temperature'], data['actual_water_level'], alpha=0.7)
        axes[1, 1].set_xlabel('Temperature')
        axes[1, 1].set_ylabel('Water Level')
        axes[1, 1].set_title('Temperature vs Water Level')
        
        plt.tight_layout()
        plt.savefig('rust_visualizations.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print statistics
        r_squared = data['predicted_water_level'].corr(data['actual_water_level']) ** 2
        mse = np.mean((data['actual_water_level'] - data['predicted_water_level']) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(data['actual_water_level'] - data['predicted_water_level']))
        
        print(f"\nModel Performance:")
        print(f"R-squared: {r_squared:.4f}")
        print(f"MSE: {mse:.6f}")
        print(f"RMSE: {rmse:.6f}")
        print(f"MAE: {mae:.6f}")
        
    except FileNotFoundError:
        print("Error: plot_data.csv not found. Please run the Rust program first.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
