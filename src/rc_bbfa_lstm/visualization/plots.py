
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


class DataVisualizer:
    """
    Handles data visualization and saves all plots
    in the project's results directory.
    """

    def __init__(self, project_root=None):

        # Project root directory
        if project_root is None:
            self.project_root = Path(__file__).resolve().parents[3]
        else:
            self.project_root = Path(project_root).resolve()

        # Results directory
        self.results_dir = self.project_root / "results"

        # Create results directory if it doesn't exist
        self.results_dir.mkdir(parents=True, exist_ok=True)

        # Visualization palette
        self.palette = ['#164B57', '#3DB37F']

    def _save_figure(self, fig, filename):
        """
        Saves a figure in the results directory.
        """

        # Add PNG extension if not provided
        if not filename.lower().endswith(".png"):
            filename = f"{filename}.png"

        save_path = self.results_dir / filename

        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches='tight'
        )

        plt.close(fig)

        print(f"Figure saved to: {save_path}")

    def show_data(self, data, col, filename):
        """
        Plots a single time series feature and saves it.
        """

        timeseries = data[[col]].values.astype('float32')

        fig, ax = plt.subplots(figsize=(14, 5))

        ax.plot(timeseries)

        ax.set_title(f"{col} Time Series")
        ax.set_xlabel("Samples")
        ax.set_ylabel(col)

        ax.grid(alpha=0.3)

        plt.tight_layout()

        self._save_figure(fig, filename)

    def show_features(self, data, filename_prefix="feature"):
        """
        Plots and saves the distribution of each numerical feature
        separately.
        """

        features = data.select_dtypes(
            include=np.number
        ).columns

        for feat in features:

            fig, ax = plt.subplots(figsize=(8, 5))

            sns.histplot(
                data=data,
                x=feat,
                color=self.palette[0],
                ax=ax
            )

            ax.set_title(f"Distribution of {feat}")
            ax.set_xlabel(feat)
            ax.set_ylabel("Frequency")

            plt.tight_layout()

            self._save_figure(
                fig,
                f"{filename_prefix}_{feat}"
            )

    def show_all_features_once(
        self,
        data,
        filename="all_features_distribution",
        n_cols=4
    ):
        """
        Plots all numerical feature distributions
        in a single figure and saves it.
        """

        features = data.select_dtypes(
            include=np.number
        ).columns

        n = len(features)

        if n == 0:
            raise ValueError("No numerical features found.")

        n_rows = (n + n_cols - 1) // n_cols

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(20, 5 * n_rows),
            constrained_layout=True
        )

        axes = np.array(axes).flatten()

        for i, feat in enumerate(features):

            sns.histplot(
                data=data,
                x=feat,
                color=self.palette[0],
                ax=axes[i]
            )

            axes[i].set_title(feat, fontsize=12, pad=12)
            axes[i].set_xlabel(feat, fontsize=10, labelpad=8)
            axes[i].set_ylabel("Frequency", fontsize=10, labelpad=8)

            axes[i].tick_params(
                axis='both',
                labelsize=9
            )

        # Remove unused subplots
        for j in range(n, len(axes)):
            fig.delaxes(axes[j])

        fig.suptitle(
            "Distribution of Numerical Features",
            fontsize=16
        )

        self._save_figure(fig, filename)

    def plot_history(self, history, filename):
        """
        Plots and saves training and validation loss and MAE.
        """

        fig, axes = plt.subplots(
            1, 2,
            figsize=(14, 5)
        )

        # Loss
        axes[0].plot(
            history.history['loss'],
            label='Train Loss'
        )

        axes[0].plot(
            history.history['val_loss'],
            label='Validation Loss'
        )

        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('MSE Loss')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        # MAE
        axes[1].plot(
            history.history['mae'],
            label='Train MAE'
        )

        axes[1].plot(
            history.history['val_mae'],
            label='Validation MAE'
        )

        axes[1].set_title('Model MAE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()

        self._save_figure(fig, filename)

    def plot_predictions(
        self,
        y_actual,
        y_predicted,
        filename,
        model_name="Model",
        figsize=(14, 5),
        target_name="Bike Rentals (cnt)"
    ):
        """
        Plots and saves actual vs predicted values.

        Parameters
        ----------
        y_actual : array-like
            Actual target values.

        y_predicted : array-like
            Predicted target values.

        filename : str
            Output image filename.

        model_name : str
            Name of the model.

        figsize : tuple
            Figure dimensions.

        target_name : str
            Name of the target variable.
        """

        fig, ax = plt.subplots(figsize=figsize)

        ax.plot(
            y_actual,
            label="Actual",
            linewidth=2
        )

        ax.plot(
            y_predicted,
            label="Predicted",
            linewidth=2
        )

        ax.set_title(
            f"{model_name} - Actual vs Predicted"
        )

        ax.set_xlabel("Test Samples")
        ax.set_ylabel(target_name)

        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()

        self._save_figure(fig, filename)
