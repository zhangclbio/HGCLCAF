from __future__ import division

class Dataset(object):
    def __init__(self, opt, dataset):
        self.data_set = dataset
        self.nums = opt.validation

    def __getitem__(self, index):
        fold_data = self.data_set['ld'][index]

        # Preserve the positional interface expected by the training pipeline.
        return (fold_data['ID'],
                fold_data['IL'],
                fold_data['train'],
                fold_data['test'],
                self.data_set['ld_p'],
                self.data_set['ld_true'],
                self.data_set['independent'][0]['test'],
                fold_data['train_adj'])

    def __len__(self):
        return self.nums
