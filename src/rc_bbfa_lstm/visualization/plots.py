
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

class DataVisualizer:

    def show_data(self, data, col):
        timeseries = data[[col]].values.astype('float32')

        plt.plot(timeseries)
        plt.show()

    def show_features(self, data):
        palette = ['#164B57', '#3DB37F']

        for feat in data.columns:
            if data[feat].dtype != 'object':
                sns.histplot(data, x=feat, color=palette[0])
                plt.show()

    def show_all_features_once(self, data):
        palette = ['#164B57', '#3DB37F']

        features = data.select_dtypes(exclude='object').columns

        n = len(features)
        n_cols = 4
        n_rows = (n + n_cols - 1) // n_cols

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(20, 13),
            constrained_layout=True
        )

        axes = np.array(axes).flatten()

        for i, feat in enumerate(features):
            sns.histplot(
                data=data,
                x=feat,
                color=palette[0],
                ax=axes[i]
            )

            axes[i].set_title(feat, fontsize=12, pad=12)
            axes[i].set_xlabel(feat, fontsize=10, labelpad=8)
            axes[i].set_ylabel('Frequency', fontsize=10, labelpad=8)

            axes[i].tick_params(axis='both', labelsize=9)

        # حذف نمودارهای اضافی
        for j in range(n, len(axes)):
            fig.delaxes(axes[j])

        fig.suptitle('Distribution of Numerical Features', fontsize=16, y=1.02)

        plt.show()
