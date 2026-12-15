import os
import kagglehub
import pandas as pd
import matplotlib.pyplot as plt

script_dir = os.path.dirname(os.path.abspath(__file__))

def read_train_test_df() -> list[pd.DataFrame, pd.DataFrame]:
    # Download latest version
    if not os.path.exists(os.path.join(os.path.join(script_dir, 'data'))):
        os.mkdir(os.path.join(os.path.join(script_dir, 'data')))
    if not os.listdir(os.path.join(os.path.join(script_dir, 'data'))):
        path = kagglehub.competition_download('house-prices-advanced-regression-techniques', output_dir=os.path.join(script_dir, 'data'))
        print("Path to competition files:", path)

    df_train = pd.read_csv(os.path.join(script_dir, 'data', 'train.csv'))
    df_test = pd.read_csv(os.path.join(script_dir, 'data', 'test.csv'))
    return df_train, df_test

def write_submission(data: pd.DataFrame, info: str, file_name: str = 'search_cv.csv') -> None:
    submission_dir = os.path.join(os.path.join(script_dir, 'result'))
    if not os.path.exists(submission_dir):
        os.mkdir(submission_dir)
    submission_path = os.path.join(os.path.join(submission_dir, file_name))
    data.to_csv(submission_path, index=False)
    print(f'{info} wrote by path: {submission_path}')


def write_history_losses(train_losses, val_losses, zoom_start: int = 4, file_name: str = 'losses.png'):
    result_dir = os.path.join(script_dir, 'result')
    os.makedirs(result_dir, exist_ok=True)
    plot_path = os.path.join(result_dir, file_name)

    epochs = range(1, len(train_losses) + 1)
    zoom_start = zoom_start if len(epochs) > 4 else 0
    figure, (overview, detail) = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')

    overview.set(title='All epochs', xlabel='Epoch', ylabel='RMSE of log(SalePrice)', yscale='log')
    detail.set(title=f'From epoch {zoom_start + 1}', xlabel='Epoch', ylabel='RMSE of log(SalePrice)')
    for losses, color, label in [
        (train_losses, 'green', 'Train loss'),
        (val_losses, 'orange', 'Validation loss'),
    ]:
        overview.plot(epochs, losses, color=color, label=label)
        detail.plot(epochs[zoom_start:], losses[zoom_start:], color=color, label=label)

    overview.legend()
    detail.legend()
    figure.savefig(plot_path, dpi=300)
    plt.show()
    plt.close(figure)

