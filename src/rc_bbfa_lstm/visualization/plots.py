
import matplotlib.pyplot as plt
import seaborn as sns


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
