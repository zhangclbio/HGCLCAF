import torch
from prepareData import prepare_data
import numpy as np
from torch import optim
from param import parameter_parser
from Module import HGCMLDA

import utils 
from utils import get_L2reg, Myloss, kl_loss

from Calculate_Metrics import Metric_fun
from trainData import Dataset
import ConstructHW

import warnings
import random

warnings.filterwarnings('ignore')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



def train_epoch(model, train_data, optim, opt):
    model.train()
    regression_crit = Myloss()

    one_index = train_data[2][0].to(device).t().tolist()
    zero_index = train_data[2][1].to(device).t().tolist()

    dis_sim_integrate_tensor = train_data[0].to(device)
    lnc_sim_integrate_tensor = train_data[1].to(device)

    concat_lncRNA = lnc_sim_integrate_tensor.detach().cpu().numpy()
    concat_lnc_tensor = torch.FloatTensor(concat_lncRNA).to(device)

    # Build complementary KNN- and GMM-based hypergraph views.
    G_lnc_Kn = ConstructHW.constructHW_knn(concat_lnc_tensor.detach().cpu().numpy(), K_neigs=[opt.k],
                                           is_probH=False).to(device)
    G_lnc_Gm = ConstructHW.constructHW_gmm(concat_lnc_tensor.detach().cpu().numpy(), clusters=[opt.g]).to(device)

    concat_dis = dis_sim_integrate_tensor.detach().cpu().numpy()
    concat_dis_tensor = torch.FloatTensor(concat_dis).to(device)
    G_dis_Kn = ConstructHW.constructHW_knn(concat_dis_tensor.detach().cpu().numpy(), K_neigs=[opt.k],
                                           is_probH=False).to(device)
    G_dis_Gm = ConstructHW.constructHW_gmm(concat_dis_tensor.detach().cpu().numpy(), clusters=[opt.g]).to(device)

    loss_kl = kl_loss(310, 2853)

    for epoch in range(1, opt.epoch + 1):
        model.train()

        score, lnc_cl_loss, dis_cl_loss, reconstruction_VAE = model(concat_lnc_tensor, concat_dis_tensor,
                                                                    G_lnc_Kn, G_lnc_Gm, G_dis_Kn, G_dis_Gm,
                                                                    train_data[7].to(device),
                                                                    train_data[7].T.to(device))

        loss_k = loss_kl(model.z_disease_log_std, model.z_disease_mean, model.z_lncRNA_log_std, model.z_lncRNA_mean)
        reconstruction_VAE = reconstruction_VAE.float()

        loss_v = loss_k + regression_crit(one_index, zero_index, train_data[7].to(device), reconstruction_VAE)
        recover_loss = regression_crit(one_index, zero_index, train_data[7].to(device), score)

        tol_loss = recover_loss + opt.phi * (lnc_cl_loss + dis_cl_loss) + opt.gamma * loss_v

        optim.zero_grad()
        tol_loss.backward()
        optim.step()

    # Evaluate once after the configured number of optimizer updates.
    return test(model, train_data, concat_lnc_tensor, concat_dis_tensor,
                G_lnc_Kn, G_lnc_Gm, G_dis_Kn, G_dis_Gm)


def test(model, data, concat_lnc_tensor, concat_dis_tensor, G_lnc_Kn, G_lnc_Gm, G_dis_Kn, G_dis_Gm):
    model.eval()
    with torch.no_grad():
        score, _, _, _ = model(concat_lnc_tensor, concat_dis_tensor, G_lnc_Kn, G_lnc_Gm, G_dis_Kn, G_dis_Gm,
                               data[7].to(device), data[7].T.to(device))

    test_one_index = data[3][0].t().tolist()
    test_zero_index = data[3][1].t().tolist()

    true_one = data[5][test_one_index]
    true_zero = data[5][test_zero_index]
    pre_one = score[test_one_index]
    pre_zero = score[test_zero_index]

    test_one_index_independent = data[6][0].t().tolist()
    test_zero_index_independent = data[6][1].t().tolist()

    true_one_independent = data[5][test_one_index_independent]
    true_zero_independent = data[5][test_zero_index_independent]
    pre_one_independent = score[test_one_index_independent]
    pre_zero_independent = score[test_zero_index_independent]

    return true_one, true_zero, pre_one, pre_zero, true_one_independent, true_zero_independent, pre_one_independent, pre_zero_independent


def evaluate_validation(true_one, true_zero, pre_one, pre_zero, flag):
    Metric = Metric_fun()
    seed = 3
    test_po_num = true_one.shape[0]
    test_index = np.array(np.where(true_zero == 0))
    np.random.seed(seed)
    np.random.shuffle(test_index.T)
    # Match the number of negatives to the observed positive associations.
    test_ne_index = tuple(test_index[:, :test_po_num])
    eval_true_zero = true_zero[test_ne_index]
    eval_true_data = torch.cat([true_one, eval_true_zero])
    eval_pre_zero = pre_zero[test_ne_index]
    eval_pre_data = torch.cat([pre_one, eval_pre_zero])

    eval_true_data_save = eval_true_data.detach().cpu().numpy().flatten()
    eval_pre_data_save = eval_pre_data.detach().cpu().numpy().flatten()

    np.savetxt(str(flag + 1) + 'true_valid.txt', eval_true_data_save, fmt='%.4f', delimiter=' ')
    np.savetxt(str(flag + 1) + 'predict_valid.txt', eval_pre_data_save, fmt='%.4f', delimiter=' ')

    metrics_tensor = Metric.cv_mat_model_evaluate(eval_true_data, eval_pre_data)
    if isinstance(metrics_tensor, torch.Tensor):
        metrics_array = metrics_tensor.cpu().numpy()
    else:
        metrics_array = np.array(metrics_tensor)

    return metrics_array


def evaluate_test(true_one_independent, true_zero_independent, pre_one_independent, pre_zero_independent, flag):
    Metric2 = Metric_fun()
    test_po_num_independent = true_one_independent.shape[0]
    test_index_independent = np.array(np.where(true_zero_independent == 0))
    np.random.shuffle(test_index_independent.T)
    test_ne_index_independent = tuple(test_index_independent[:, :test_po_num_independent])
    eval_true_zero2 = true_zero_independent[test_ne_index_independent]
    eval_true_data2 = torch.cat([true_one_independent, eval_true_zero2])
    eval_pre_zero2 = pre_zero_independent[test_ne_index_independent]
    eval_pre_data2 = torch.cat([pre_one_independent, eval_pre_zero2])

    eval_true_data2_save = eval_true_data2.detach().cpu().numpy().flatten()
    eval_pre_data2_save = eval_pre_data2.detach().cpu().numpy().flatten()

    np.savetxt(str(flag + 1) + 'true_ind_test.txt', eval_true_data2_save, fmt='%.4f', delimiter=' ')
    np.savetxt(str(flag + 1) + 'predict_ind_test.txt', eval_pre_data2_save, fmt='%.4f', delimiter=' ')

    metrics_tensor_independent = Metric2.cv_mat_model_evaluate(eval_true_data2, eval_pre_data2)
    if isinstance(metrics_tensor_independent, torch.Tensor):
        metrics_array_ind = metrics_tensor_independent.cpu().numpy()
    else:
        metrics_array_ind = np.array(metrics_tensor_independent)

    return metrics_array_ind


def main(opt):
    # Use the hyperparameters reported for the final experimental setting.
    opt.k = 9
    opt.g = 5
    opt.beta = 0.04
    opt.phi = 0.1
    opt.gamma = 0.05
    opt.lr = 0.00005


    utils.args.beta = opt.beta


    dataset = prepare_data(opt)
    train_data = Dataset(opt, dataset)
    metrics_cross = np.zeros((1, 6))
    metrics_independent = np.zeros((1, 6))

    # Train and evaluate each cross-validation fold independently.
    for i in range(opt.validation):

        hidden_list = [512, 256]
        num_proj_hidden = 256

        model = HGCMLDA(opt.lnc_num, opt.dis_num, hidden_list, num_proj_hidden, opt)
        model.to(device)

        optimizer = optim.Adam(model.parameters(), lr=opt.lr)

        true_score_one, true_score_zero, pre_score_one, pre_score_zero, true_score_one_independent, true_score_zero_independent, pre_score_one_independent, pre_score_zero_independent = train_epoch(
            model, train_data[i], optimizer, opt)

        metrics_value = evaluate_validation(true_score_one, true_score_zero, pre_score_one, pre_score_zero, i)
        metrics_cross = metrics_cross + metrics_value
        metrics_value2 = evaluate_test(true_score_one_independent, true_score_zero_independent,
                                       pre_score_one_independent, pre_score_zero_independent, i)
        metrics_independent = metrics_independent + metrics_value2

        print(f'Fold {i + 1}/{opt.validation} completed ({opt.epoch} epochs).', flush=True)
        print('Metric order: F1, Accuracy, Sensitivity, Specificity, Precision, MCC', flush=True)
        print('CV fold:', metrics_value, flush=True)
        print('Independent test:', metrics_value2, flush=True)

    metrics_cross_avg = metrics_cross / opt.validation
    metrics_independent_avg = metrics_independent / 5

    print('Mean CV metrics:', metrics_cross_avg, flush=True)
    print('Mean independent-test metrics:', metrics_independent_avg, flush=True)




if __name__ == '__main__':
    setup_seed(3407)
    args = parameter_parser()
    main(args)
