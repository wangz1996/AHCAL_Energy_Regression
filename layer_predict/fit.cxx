

void process_branch(const char* branch_name, const char* output_file){
    std::vector<float> e, reso, reso_fwhm, mean_values;
    TFile *fout = new TFile(output_file, "RECREATE");
    std::vector<TH1D*> hs;
    std::vector<int> veci{5,10, 20, 30, 40, 50, 60, 70, 80, 100};
    
    std::cout << "========================================" << std::endl;
    std::cout << "Processing branch: " << branch_name << std::endl;
    std::cout << "Output file: " << output_file << std::endl;
    std::cout << "========================================" << std::endl;
    
    for(auto i : veci){
        if(i == 90 || i == 110) continue;
        
        ROOT::RDataFrame df("EventTree", Form("MC_pi_%i_multi_prediction.root", i));
        float xmin = 0.;
        float xmax = float(i * 1600.);
        xmin = 0.;
        xmax = xmax > 130000. ? 130000. : xmax;
        
        TH1D *h = new TH1D(Form("h%i", i), Form("KE %i", i), 100, xmin, xmax);
        df.Foreach([h](const double& e){h->Fill(e);}, {branch_name});
    // 使用半高全宽(FWHM)/2.35来估算RMS，取最大值为均值
    double max_bin = h->GetMaximumBin();
    double mean = h->GetBinCenter(max_bin);  // 取最大值为均值
    
    // 计算半高全宽(FWHM)
    double max_value = h->GetMaximum();
    double half_max = max_value / 2.0;
    
    // 找到半高全宽的两个点
    int left_bin = max_bin;
    int right_bin = max_bin;
    
    // 向左搜索半高点
    while (left_bin > 1 && h->GetBinContent(left_bin) > half_max) {
        left_bin--;
    }
    
    // 向右搜索半高点
    while (right_bin < h->GetNbinsX() && h->GetBinContent(right_bin) > half_max) {
        right_bin++;
    }
    
    // 使用线性插值计算更精确的FWHM
    double left_edge, right_edge;
    
    // 左边缘线性插值
    if (left_bin > 1) {
        double y1 = h->GetBinContent(left_bin);
        double y2 = h->GetBinContent(left_bin + 1);
        double x1 = h->GetBinCenter(left_bin);
        double x2 = h->GetBinCenter(left_bin + 1);
        left_edge = x1 + (x2 - x1) * (half_max - y1) / (y2 - y1);
    } else {
        left_edge = h->GetBinLowEdge(left_bin);
    }
    
    // 右边缘线性插值
    if (right_bin < h->GetNbinsX()) {
        double y1 = h->GetBinContent(right_bin);
        double y2 = h->GetBinContent(right_bin + 1);
        double x1 = h->GetBinCenter(right_bin);
        double x2 = h->GetBinCenter(right_bin + 1);
        right_edge = x1 + (x2 - x1) * (half_max - y1) / (y2 - y1);
    } else {
        right_edge = h->GetBinLowEdge(right_bin + 1);
    }

    left_edge = h->GetBinCenter(left_bin);
    right_edge = h->GetBinCenter(right_bin);
    
    double fwhm = right_edge - left_edge;
    
    // 使用FWHM/2.35估算RMS
    double rms = fwhm / 2.35;
    
    // 使用高斯函数拟合，仅使用FWHM范围内的数据
    TF1 *gauss = new TF1("gauss", "[0]*exp(-0.5*((x-[1])/[2])^2)", left_edge, right_edge);
    gauss->SetParameters(max_value, mean, rms);
    gauss->SetParNames("Amplitude", "Mean", "Sigma");
    
    // 设置参数范围
    gauss->SetParLimits(0, 0, max_value * 2);  // 幅度
    gauss->SetParLimits(1, mean * 0.8, mean * 1.2);  // 均值
    gauss->SetParLimits(2, rms * 0.5, rms * 2.0);   // 标准差
    
    // 仅使用FWHM范围内的数据进行拟合
    // 可选：使用更严格的FWHM范围（例如0.8*FWHM）
    double strict_left = mean - 0.6 * fwhm;   // 使用0.8*FWHM范围
    double strict_right = mean + 0.6 * fwhm;
    
    // 确保范围在直方图范围内
    if (strict_left < h->GetBinLowEdge(1)) strict_left = h->GetBinLowEdge(1);
    if (strict_right > h->GetBinLowEdge(h->GetNbinsX() + 1)) strict_right = h->GetBinLowEdge(h->GetNbinsX() + 1);
    
    h->Fit(gauss, "R", "", strict_left, strict_right);
    
    // 打印参数
    std::cout<< "=== KE " << i << " GeV ===" << std::endl;
    std::cout<< "Peak position (bin center): " << mean << std::endl;
    std::cout<< "Full FWHM range: [" << left_edge << ", " << right_edge << "]" << std::endl;
    std::cout<< "Fitting range: [" << strict_left << ", " << strict_right << "]" << std::endl;
    std::cout<< "FWHM: " << fwhm << std::endl;
    std::cout<< "FWHM/2.35 (estimated RMS): " << fwhm/2.35 << std::endl;
    std::cout<< "Fitted Mean: " << gauss->GetParameter(1) << std::endl;
    std::cout<< "Fitted RMS: " << gauss->GetParameter(2) << std::endl;
    std::cout<< "Resolution (RMS/Mean): " << gauss->GetParameter(2)/gauss->GetParameter(1) << std::endl;
    std::cout<< "Chi2/NDF: " << gauss->GetChisquare()/gauss->GetNDF() << std::endl;
    std::cout<< "Total Entries: " << h->GetEntries() << std::endl;
    
    // 计算拟合范围内的条目数
    int fit_bins = 0;
    for (int bin = 1; bin <= h->GetNbinsX(); bin++) {
        double bin_center = h->GetBinCenter(bin);
        if (bin_center >= strict_left && bin_center <= strict_right) {
            fit_bins++;
        }
    }
    std::cout<< "Fitting range bins: " << fit_bins << std::endl;
    std::cout<< "=========================" << std::endl;
    
    hs.push_back(h);
    e.push_back(float(i));
    
    // 存储分辨率（使用拟合的RMS除以真实能量）
    double fitted_mean = gauss->GetParameter(1);  // 单位：MeV
    double fitted_sigma = gauss->GetParameter(2);  // 单位：MeV
    double true_energy_mev = float(i) * 1000.;  // 转换为MeV
    
    // 分辨率：sigma / 真实能量
    double resolution = fitted_sigma / true_energy_mev;
    reso.push_back(resolution);
    reso_fwhm.push_back(fwhm / 2.35 / true_energy_mev);
    
    // 存储均值（归一化到真实能量）：预测均值/真实能量
    double normalized_mean = fitted_mean / true_energy_mev;
    mean_values.push_back(normalized_mean);
    }
    
    // 创建TGraph对象
    // g_reso: 分辨率 vs 能量
    TGraph *g_reso = new TGraph(e.size(), &e[0], &reso[0]);
    g_reso->SetName("g_reso");
    g_reso->SetTitle("Resolution vs KE");
    g_reso->GetXaxis()->SetTitle("KE [GeV]");
    g_reso->GetYaxis()->SetTitle("Resolution (#sigma/KE)");
    
    // g_mean: 预测均值/真实能量 vs 能量
    TGraph *g_mean = new TGraph(e.size(), &e[0], &mean_values[0]);
    g_mean->SetName("g_mean");
    g_mean->SetTitle("Normalized Mean vs KE");
    g_mean->GetXaxis()->SetTitle("KE [GeV]");
    g_mean->GetYaxis()->SetTitle("Predicted Mean / True Energy");
    
    // 保留旧版本的图（用于兼容性）
    TGraph *g_fwhm = new TGraph(e.size(), &e[0], &reso_fwhm[0]);
    g_fwhm->SetName("g_fwhm");
    g_fwhm->SetTitle("Resolution (FWHM) vs KE");
    g_fwhm->GetXaxis()->SetTitle("KE [GeV]");
    g_fwhm->GetYaxis()->SetTitle("Resolution (FWHM/2.35/KE)");
    
    // Yukun参考数据（可选）
    std::vector<float> e2, reso2;
    e2 = std::vector<float>{10.13, 20., 30., 40., 50.09, 59.95, 70., 80., 100., 120.};
    reso2 = std::vector<float>{0.1607, 0.1354, 0.1097, 0.0958, 0.0860, 0.0771, 0.0706, 0.0652, 0.06, 0.055};
    TGraph *g2 = new TGraph(e2.size(), &e2[0], &reso2[0]);
    g2->SetName("g_60");
    g2->SetTitle("Reference Resolution vs KE");
    g2->GetXaxis()->SetTitle("KE [GeV]");
    g2->GetYaxis()->SetTitle("Resolution");
    
    // 写入文件
    fout->cd();
    
    // 写入直方图
    for(int i = 0; i < hs.size(); i++){
        hs[i]->Write();
    }
    
    // 写入TGraph
    g_reso->Write();
    g_mean->Write();
    g_fwhm->Write();
    g2->Write();
    
    std::cout << "  - g_reso: 分辨率图" << std::endl;
    std::cout << "  - g_mean: 归一化均值图" << std::endl;
    std::cout << "  - g_fwhm: FWHM分辨率图（兼容旧版本）" << std::endl;
    
    fout->Close();
    std::cout << "Completed processing branch: " << branch_name << std::endl;
    std::cout << "========================================" << std::endl;
}

void process_bagging(const char* output_file){
    std::vector<float> e, reso, reso_fwhm, mean_values;
    TFile *fout = new TFile(output_file, "RECREATE");
    std::vector<TH1D*> hs;
    std::vector<int> veci{5,10, 20, 30, 40, 50, 60, 70, 80, 100};
    
    std::cout << "========================================" << std::endl;
    std::cout << "Processing bagging (average of score_mlp, score_cnn, score_parnet)" << std::endl;
    std::cout << "Output file: " << output_file << std::endl;
    std::cout << "========================================" << std::endl;
    
    for(auto i : veci){
        if(i == 90 || i == 110) continue;
        
        ROOT::RDataFrame df("EventTree", Form("MC_pi_%i_multi_prediction.root", i));
        
        // 计算三个score的平均值作为score_bagging
        auto bagging_df = df.Define("score_bagging", "(score_mlp + score_cnn + score_parnet) / 3.0");
        
        float xmin = 0.;
        float xmax = float(i * 1600.);
        xmin = 0.;
        xmax = xmax > 130000. ? 130000. : xmax;
        
        TH1D *h = new TH1D(Form("h%i", i), Form("KE %i", i), 100, xmin, xmax);
        bagging_df.Foreach([h](const double& e){h->Fill(e);}, {"score_bagging"});
        
        // 使用半高全宽(FWHM)/2.35来估算RMS，取最大值为均值
        double max_bin = h->GetMaximumBin();
        double mean = h->GetBinCenter(max_bin);  // 取最大值为均值
        
        // 计算半高全宽(FWHM)
        double max_value = h->GetMaximum();
        double half_max = max_value / 2.0;
        
        // 找到半高全宽的两个点
        int left_bin = max_bin;
        int right_bin = max_bin;
        
        // 向左搜索半高点
        while (left_bin > 1 && h->GetBinContent(left_bin) > half_max) {
            left_bin--;
        }
        
        // 向右搜索半高点
        while (right_bin < h->GetNbinsX() && h->GetBinContent(right_bin) > half_max) {
            right_bin++;
        }
        
        // 使用线性插值计算更精确的FWHM
        double left_edge, right_edge;
        
        // 左边缘线性插值
        if (left_bin > 1) {
            double y1 = h->GetBinContent(left_bin);
            double y2 = h->GetBinContent(left_bin + 1);
            double x1 = h->GetBinCenter(left_bin);
            double x2 = h->GetBinCenter(left_bin + 1);
            left_edge = x1 + (x2 - x1) * (half_max - y1) / (y2 - y1);
        } else {
            left_edge = h->GetBinLowEdge(left_bin);
        }
        
        // 右边缘线性插值
        if (right_bin < h->GetNbinsX()) {
            double y1 = h->GetBinContent(right_bin);
            double y2 = h->GetBinContent(right_bin + 1);
            double x1 = h->GetBinCenter(right_bin);
            double x2 = h->GetBinCenter(right_bin + 1);
            right_edge = x1 + (x2 - x1) * (half_max - y1) / (y2 - y1);
        } else {
            right_edge = h->GetBinLowEdge(right_bin + 1);
        }

        left_edge = h->GetBinCenter(left_bin);
        right_edge = h->GetBinCenter(right_bin);
        
        double fwhm = right_edge - left_edge;
        
        // 使用FWHM/2.35估算RMS
        double rms = fwhm / 2.35;
        
        // 使用高斯函数拟合，仅使用FWHM范围内的数据
        TF1 *gauss = new TF1("gauss", "[0]*exp(-0.5*((x-[1])/[2])^2)", left_edge, right_edge);
        gauss->SetParameters(max_value, mean, rms);
        gauss->SetParNames("Amplitude", "Mean", "Sigma");
        
        // 设置参数范围
        gauss->SetParLimits(0, 0, max_value * 2);  // 幅度
        gauss->SetParLimits(1, mean * 0.8, mean * 1.2);  // 均值
        gauss->SetParLimits(2, rms * 0.5, rms * 2.0);   // 标准差
        
        // 仅使用FWHM范围内的数据进行拟合
        double strict_left = mean - 0.6 * fwhm;
        double strict_right = mean + 0.6 * fwhm;
        
        // 确保范围在直方图范围内
        if (strict_left < h->GetBinLowEdge(1)) strict_left = h->GetBinLowEdge(1);
        if (strict_right > h->GetBinLowEdge(h->GetNbinsX() + 1)) strict_right = h->GetBinLowEdge(h->GetNbinsX() + 1);
        
        h->Fit(gauss, "R", "", strict_left, strict_right);
        
        // 打印参数
        std::cout<< "=== KE " << i << " GeV (Bagging) ===" << std::endl;
        std::cout<< "Peak position (bin center): " << mean << std::endl;
        std::cout<< "Full FWHM range: [" << left_edge << ", " << right_edge << "]" << std::endl;
        std::cout<< "Fitting range: [" << strict_left << ", " << strict_right << "]" << std::endl;
        std::cout<< "FWHM: " << fwhm << std::endl;
        std::cout<< "FWHM/2.35 (estimated RMS): " << fwhm/2.35 << std::endl;
        std::cout<< "Fitted Mean: " << gauss->GetParameter(1) << std::endl;
        std::cout<< "Fitted RMS: " << gauss->GetParameter(2) << std::endl;
        std::cout<< "Resolution (RMS/Mean): " << gauss->GetParameter(2)/gauss->GetParameter(1) << std::endl;
        std::cout<< "Chi2/NDF: " << gauss->GetChisquare()/gauss->GetNDF() << std::endl;
        std::cout<< "Total Entries: " << h->GetEntries() << std::endl;
        std::cout<< "=========================" << std::endl;
        
        hs.push_back(h);
        e.push_back(float(i));
        
        // 存储分辨率（使用拟合的RMS除以真实能量）
        double fitted_mean = gauss->GetParameter(1);  // 单位：MeV
        double fitted_sigma = gauss->GetParameter(2);  // 单位：MeV
        double true_energy_mev = float(i) * 1000.;  // 转换为MeV
        
        // 分辨率：sigma / 真实能量
        double resolution = fitted_sigma / true_energy_mev;
        reso.push_back(resolution);
        reso_fwhm.push_back(fwhm / 2.35 / true_energy_mev);
        
        // 存储均值（归一化到真实能量）：预测均值/真实能量
        double normalized_mean = fitted_mean / true_energy_mev;
        mean_values.push_back(normalized_mean);
    }
    
    // 创建TGraph对象
    // g_reso: 分辨率 vs 能量
    TGraph *g_reso = new TGraph(e.size(), &e[0], &reso[0]);
    g_reso->SetName("g_reso");
    g_reso->SetTitle("Resolution vs KE (Bagging)");
    g_reso->GetXaxis()->SetTitle("KE [GeV]");
    g_reso->GetYaxis()->SetTitle("Resolution (#sigma/KE)");
    
    // g_mean: 预测均值/真实能量 vs 能量
    TGraph *g_mean = new TGraph(e.size(), &e[0], &mean_values[0]);
    g_mean->SetName("g_mean");
    g_mean->SetTitle("Normalized Mean vs KE (Bagging)");
    g_mean->GetXaxis()->SetTitle("KE [GeV]");
    g_mean->GetYaxis()->SetTitle("Predicted Mean / True Energy");
    
    // 保留旧版本的图（用于兼容性）
    TGraph *g_fwhm = new TGraph(e.size(), &e[0], &reso_fwhm[0]);
    g_fwhm->SetName("g_fwhm");
    g_fwhm->SetTitle("Resolution (FWHM) vs KE (Bagging)");
    g_fwhm->GetXaxis()->SetTitle("KE [GeV]");
    g_fwhm->GetYaxis()->SetTitle("Resolution (FWHM/2.35/KE)");
    
    // Yukun参考数据（可选）
    std::vector<float> e2, reso2;
    e2 = std::vector<float>{10.13, 20., 30., 40., 50.09, 59.95, 70., 80., 100., 120.};
    reso2 = std::vector<float>{0.1607, 0.1354, 0.1097, 0.0958, 0.0860, 0.0771, 0.0706, 0.0652, 0.06, 0.055};
    TGraph *g2 = new TGraph(e2.size(), &e2[0], &reso2[0]);
    g2->SetName("g_60");
    g2->SetTitle("Reference Resolution vs KE");
    g2->GetXaxis()->SetTitle("KE [GeV]");
    g2->GetYaxis()->SetTitle("Resolution");
    
    // 写入文件
    fout->cd();
    
    // 写入直方图
    for(int i = 0; i < hs.size(); i++){
        hs[i]->Write();
    }
    
    // 写入TGraph
    g_reso->Write();
    g_mean->Write();
    g_fwhm->Write();
    g2->Write();
    
    std::cout << "  - g_reso: 分辨率图" << std::endl;
    std::cout << "  - g_mean: 归一化均值图" << std::endl;
    std::cout << "  - g_fwhm: FWHM分辨率图（兼容旧版本）" << std::endl;
    
    fout->Close();
    std::cout << "Completed processing bagging" << std::endl;
    std::cout << "========================================" << std::endl;
}

void fit(){
    // 处理三个分支，分别生成三个输出文件
    process_branch("score_mlp", "reso_mlp.root");
    process_branch("score_cnn", "reso_cnn.root");
    process_branch("score_parnet", "reso_parnet.root");
    
    // 处理bagging（三个score的平均值）
    process_bagging("reso_bagging.root");
    
    std::cout << "\n所有分支处理完成！" << std::endl;
    std::cout << "生成的文件：" << std::endl;
    std::cout << "  - reso_mlp.root" << std::endl;
    std::cout << "  - reso_cnn.root" << std::endl;
    std::cout << "  - reso_parnet.root" << std::endl;
    std::cout << "  - reso_bagging.root" << std::endl;
}
