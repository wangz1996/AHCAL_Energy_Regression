#include <TFile.h>
#include <TTree.h>
#include <TGraph.h>
#include <TH2D.h>
#include <TProfile.h>
#include <TCanvas.h>
#include <TMath.h>
#include <TLegend.h>
#include <TPad.h>
#include <TLine.h>
#include <iostream>
#include <vector>

void fit(){
    // 打开输入文件
    TFile *f = TFile::Open("pred.root", "READ");
    if(!f || f->IsZombie()){
        std::cerr << "错误: 无法打开 pred.root 文件" << std::endl;
        return;
    }
    
    TTree *tree = (TTree*)f->Get("EventTree");
    if(!tree){
        std::cerr << "错误: 无法找到 EventTree" << std::endl;
        f->Close();
        return;
    }
    
    // 设置分支地址
    Double_t PredictedEnergy = 0;
    Double_t TruthEnergy = 0;
    Double_t PredictionError = 0;
    
    tree->SetBranchAddress("PredictedEnergy", &PredictedEnergy);
    tree->SetBranchAddress("TruthEnergy", &TruthEnergy);
    tree->SetBranchAddress("PredictionError", &PredictionError);
    
    Long64_t nentries = tree->GetEntries();
    std::cout << "总事件数: " << nentries << std::endl;
    
    // 读取数据
    std::vector<Double_t> pred_vec, truth_vec;
    pred_vec.reserve(nentries);
    truth_vec.reserve(nentries);
    
    // 范围限制：1GeV 到 120GeV (单位: MeV)
    const Double_t min_energy = 5000.0;  // 5 GeV
    const Double_t max_energy = 120000.0;  // 120 GeV
    
    for(Long64_t i = 0; i < nentries; i++){
        tree->GetEntry(i);
        // 过滤范围：只保留1-120GeV的数据
        if(PredictedEnergy >= min_energy && PredictedEnergy <= max_energy &&
           TruthEnergy >= min_energy && TruthEnergy <= max_energy){
            pred_vec.push_back(PredictedEnergy);
            truth_vec.push_back(TruthEnergy);
        }
    }
    
    std::cout << "有效事件数: " << pred_vec.size() << std::endl;
    
    // 创建画布显示数据分布
    TCanvas *c1 = new TCanvas("c1", "Pred vs Truth Distribution", 800, 800);
    
    // 散点图
    TH2D *h2 = new TH2D("h2", "Truth Energy vs Predicted Energy;Predicted Energy [MeV];Truth Energy [MeV]", 
                       100, min_energy, max_energy, 100, min_energy, max_energy);
    for(size_t i = 0; i < pred_vec.size(); i++){
        h2->Fill(pred_vec[i], truth_vec[i]);
    }
    h2->Draw("COLZ");
    
    // 绘制对角线参考线
    TLine *diag1 = new TLine(min_energy, min_energy, max_energy, max_energy);
    diag1->SetLineStyle(2);
    diag1->SetLineColor(kGray);
    diag1->Draw();
    
    c1->Update();
    c1->SaveAs("pred_truth_distribution.png");
    
    // 进行ProfileX：计算每个PredictedEnergy bin对应的TruthEnergy均值
    std::cout << "\n=== 计算ProfileX和修正因子 ===" << std::endl;
    
    // 计算ProfileX：对h2进行X轴投影，得到每个pred bin的truth均值
    TProfile *prof = h2->ProfileX("prof", 1, -1, "s");  // "s"表示使用RMS作为误差
    prof->SetName("profile_truth_vs_pred");
    prof->SetTitle("Profile: Truth Energy vs Predicted Energy;Predicted Energy [MeV];Mean Truth Energy [MeV]");
    
    // 创建修正因子图形：factor = mean_truth / predicted
    TGraph *g_correction_factor = new TGraph();
    g_correction_factor->SetName("g_correction_factor");
    
    TGraph *g_mean_truth = new TGraph();
    g_mean_truth->SetName("g_mean_truth");
    
    std::cout << "计算修正因子 (factor = mean_truth / predicted):" << std::endl;
    
    // 遍历ProfileX的每个bin
    for(int i = 1; i <= prof->GetNbinsX(); i++){
        double pred_center = prof->GetBinCenter(i);
        double mean_truth = prof->GetBinContent(i);
        double mean_truth_error = prof->GetBinError(i);
        
        // 跳过空bin
        if(prof->GetBinEntries(i) == 0) continue;
        
        // 计算修正因子：factor = mean_truth / predicted
        double factor = mean_truth / pred_center;
        // 因子误差（简单的误差传播）
        double factor_error = (mean_truth_error / pred_center);
        
        // 保存到图形
        int n = g_correction_factor->GetN();
        g_correction_factor->SetPoint(n, pred_center, factor);
        g_mean_truth->SetPoint(n, pred_center, mean_truth);
        
        // 打印前几个bin的信息
        if(n < 10){
            std::cout << "  Pred=" << pred_center << " MeV, Mean_Truth=" << mean_truth 
                      << " MeV, Factor=" << factor << std::endl;
        }
    }
    
    std::cout << "总有效bin数: " << g_correction_factor->GetN() << std::endl;
    
    // 绘制ProfileX和修正因子
    TCanvas *c2 = new TCanvas("c2", "Profile and Correction Factor", 1400, 600);
    c2->Divide(3, 1);
    
    // 左图：ProfileX - Mean Truth vs Predicted
    c2->cd(1);
    prof->SetMarkerStyle(20);
    prof->SetMarkerSize(1);
    prof->SetMarkerColor(kBlue);
    prof->SetLineColor(kBlue);
    prof->SetLineWidth(2);
    prof->GetXaxis()->SetRangeUser(min_energy, max_energy);
    prof->Draw("E");
    
    // 对角线参考
    TLine *diag3 = new TLine(min_energy, min_energy, max_energy, max_energy);
    diag3->SetLineStyle(3);
    diag3->SetLineColor(kGray);
    diag3->Draw();
    
    TLegend *leg1 = new TLegend(0.15, 0.7, 0.45, 0.9);
    leg1->SetBorderSize(0);
    leg1->SetFillStyle(0);
    leg1->AddEntry(prof, "ProfileX (Mean Truth)", "PLE");
    leg1->AddEntry(diag3, "y = x", "L");
    leg1->Draw();
    
    // 中图：修正因子
    c2->cd(2);
    g_correction_factor->SetMarkerStyle(20);
    g_correction_factor->SetMarkerSize(1);
    g_correction_factor->SetMarkerColor(kRed);
    g_correction_factor->SetLineColor(kRed);
    g_correction_factor->SetLineWidth(2);
    g_correction_factor->GetXaxis()->SetTitle("Predicted Energy [MeV]");
    g_correction_factor->GetYaxis()->SetTitle("Correction Factor (Mean Truth / Predicted)");
    g_correction_factor->GetXaxis()->SetRangeUser(min_energy, max_energy);
    g_correction_factor->Draw("APL");
    
    // 水平参考线 y=1
    TLine *one_line = new TLine(min_energy, 1.0, max_energy, 1.0);
    one_line->SetLineStyle(2);
    one_line->SetLineColor(kBlack);
    one_line->Draw();
    
    TLegend *leg2 = new TLegend(0.15, 0.7, 0.45, 0.9);
    leg2->SetBorderSize(0);
    leg2->SetFillStyle(0);
    leg2->AddEntry(g_correction_factor, "Correction Factor", "PL");
    leg2->AddEntry(one_line, "Factor = 1.0", "L");
    leg2->Draw();
    
    // 右图：2D直方图 + ProfileX叠加
    c2->cd(3);
    h2->Draw("COLZ");
    
    // 叠加ProfileX
    prof->SetMarkerStyle(20);
    prof->SetMarkerSize(1.5);
    prof->SetMarkerColor(kRed);
    prof->SetLineColor(kRed);
    prof->SetLineWidth(2);
    prof->Draw("E SAME");
    
    TLine *diag4 = new TLine(min_energy, min_energy, max_energy, max_energy);
    diag4->SetLineStyle(3);
    diag4->SetLineColor(kGray);
    diag4->Draw();
    
    TLegend *leg3 = new TLegend(0.15, 0.7, 0.5, 0.9);
    leg3->SetBorderSize(0);
    leg3->SetFillStyle(0);
    leg3->AddEntry(h2, "Data Distribution", "F");
    leg3->AddEntry(prof, "ProfileX", "PLE");
    leg3->AddEntry(diag4, "y = x", "L");
    leg3->Draw();
    
    c2->Update();
    c2->SaveAs("correction_factor_result.png");
    
    // 保存修正因子到文件
    TFile *fout = new TFile("correction_function.root", "RECREATE");
    
    // 保存ProfileX
    prof->Write();
    
    // 保存修正因子图形
    g_correction_factor->Write();
    g_mean_truth->Write();
    
    // 保存数据图形
    h2->Write();
    
    // 保存为TGraph用于插值（便于在ROOT中使用）
    // 创建一个可以用于插值的TGraph
    TGraph *g_factor_for_interpolation = new TGraph(*g_correction_factor);
    g_factor_for_interpolation->SetName("correction_factor_graph");
    g_factor_for_interpolation->Write();
    
    // 保存修正因子到文本文件（便于在其他地方使用）
    FILE *param_file = fopen("correction_parameters.txt", "w");
    fprintf(param_file, "# Correction Factor Parameters\n");
    fprintf(param_file, "# Energy Range: %.1f - %.1f MeV (%.1f - %.1f GeV)\n", min_energy, max_energy, min_energy/1000.0, max_energy/1000.0);
    fprintf(param_file, "# Method: ProfileX - factor = mean_truth / predicted\n");
    fprintf(param_file, "# Format: Predicted_Energy[MeV]  Mean_Truth[MeV]  Correction_Factor\n");
    fprintf(param_file, "#\n");
    
    // 保存所有bin的因子
    for(int i = 0; i < g_correction_factor->GetN(); i++){
        double x, y;
        g_correction_factor->GetPoint(i, x, y);
        double mean_truth_val = g_mean_truth->GetY()[i];
        fprintf(param_file, "%.2f  %.2f  %.6f\n", x, mean_truth_val, y);
    }
    fclose(param_file);
    
    fout->Close();
    
    std::cout << "\n=== 修正因子已保存 ===" << std::endl;
    std::cout << "输出文件:" << std::endl;
    std::cout << "  - correction_function.root (ROOT文件，包含TProfile和TGraph)" << std::endl;
    std::cout << "  - correction_parameters.txt (文本文件，包含所有bin的修正因子)" << std::endl;
    std::cout << "  - pred_truth_distribution.png (数据分布图)" << std::endl;
    std::cout << "  - correction_factor_result.png (修正因子图)" << std::endl;
    
    std::cout << "\n使用方法:" << std::endl;
    std::cout << "在ROOT中使用修正因子:" << std::endl;
    std::cout << "  TFile *f = TFile::Open(\"correction_function.root\");" << std::endl;
    std::cout << "  TGraph *g_factor = (TGraph*)f->Get(\"correction_factor_graph\");" << std::endl;
    std::cout << "  double factor = g_factor->Eval(predicted_energy);" << std::endl;
    std::cout << "  double corrected_energy = predicted_energy * factor;" << std::endl;
    
    // 清理
    f->Close();
}
