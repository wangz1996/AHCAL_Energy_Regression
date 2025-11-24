// 从直方图计算FWHM的函数
double calculateFWHM(TH1D *h) {
    if(!h || h->GetEntries() < 10) return 0.0;
    
    // 找到最大值bin
    int max_bin = h->GetMaximumBin();
    double max_value = h->GetMaximum();
    double half_max = max_value / 2.0;
    
    // 向左搜索：找到最后一个大于half_max的bin
    int left_bin = max_bin;
    while (left_bin > 1 && h->GetBinContent(left_bin - 1) > half_max) {
        left_bin--;
    }
    
    // 向右搜索：找到最后一个大于half_max的bin
    int right_bin = max_bin;
    while (right_bin < h->GetNbinsX() && h->GetBinContent(right_bin + 1) > half_max) {
        right_bin++;
    }
    
    // 使用线性插值计算更精确的FWHM
    double left_edge, right_edge;
    
    // 左边缘线性插值
    if (left_bin < h->GetNbinsX()) {
        double y1 = h->GetBinContent(left_bin);      // > half_max
        double y2 = h->GetBinContent(left_bin + 1);  // <= half_max
        if (y2 != y1) {  // 避免除零
            double x1 = h->GetBinCenter(left_bin);
            double x2 = h->GetBinCenter(left_bin + 1);
            left_edge = x1 + (x2 - x1) * (half_max - y1) / (y2 - y1);
        } else {
            left_edge = h->GetBinCenter(left_bin);
        }
    } else {
        left_edge = h->GetBinLowEdge(left_bin + 1);
    }
    
    // 右边缘线性插值
    if (right_bin < h->GetNbinsX()) {
        double y1 = h->GetBinContent(right_bin);      // > half_max
        double y2 = h->GetBinContent(right_bin + 1);  // <= half_max
        if (y2 != y1) {  // 避免除零
            double x1 = h->GetBinCenter(right_bin);
            double x2 = h->GetBinCenter(right_bin + 1);
            right_edge = x1 + (x2 - x1) * (half_max - y1) / (y2 - y1);
        } else {
            right_edge = h->GetBinCenter(right_bin);
        }
    } else {
        right_edge = h->GetBinLowEdge(right_bin + 1);
    }
    
    return right_edge - left_edge;
}

// 从直方图计算分辨率（使用高斯拟合）
double calculateResolution(TH1D *h, double true_energy_mev) {
    if(!h || h->GetEntries() < 10) return 0.0;
    
    // 找到最大值bin
    int max_bin = h->GetMaximumBin();
    double max_value = h->GetMaximum();
    double mean = h->GetBinCenter(max_bin);
    
    // 计算FWHM
    double fwhm = calculateFWHM(h);
    if(fwhm <= 0) return 0.0;  // FWHM无效
    
    double rms_est = fwhm / 2.35;
    
    // 确定拟合范围
    double left_edge = mean - 1.0 * fwhm;
    double right_edge = mean + 1.0 * fwhm;
    
    // 确保范围在直方图范围内
    if (left_edge < h->GetBinLowEdge(1)) left_edge = h->GetBinLowEdge(1);
    if (right_edge > h->GetBinLowEdge(h->GetNbinsX() + 1)) right_edge = h->GetBinLowEdge(h->GetNbinsX() + 1);
    
    // 高斯拟合
    TF1 *gauss = new TF1("gauss_fit", "[0]*exp(-0.5*((x-[1])/[2])^2)", left_edge, right_edge);
    gauss->SetParameters(max_value, mean, rms_est);
    gauss->SetParNames("Amplitude", "Mean", "Sigma");
    gauss->SetParLimits(0, 0, max_value * 2);
    gauss->SetParLimits(1, mean * 0.8, mean * 1.2);
    gauss->SetParLimits(2, rms_est * 0.5, rms_est * 2.0);
    
    h->Fit(gauss, "QRN0", "", left_edge, right_edge);
    
    double fitted_mean = gauss->GetParameter(1);
    if(fitted_mean <= 0) {  // 拟合均值无效
        delete gauss;
        return 0.0;
    }
    
    // 分辨率 = FWHM/2.35 / fitted_mean
    double resolution = (fwhm / 2.35) / fitted_mean;
    
    delete gauss;
    return resolution;
}

void draw_residual(){
    TFile *f = TFile::Open("reso_mc.root","READ");
    TFile *fcnn = TFile::Open("reso_cnn.root","READ");
    TFile *fcalopart = TFile::Open("reso_calopart.root","READ");
    TFile *fparnet = TFile::Open("reso_parnet.root","READ");
    
    // 能量列表
    std::vector<int> energy_list = {5, 10, 20, 30, 40, 50, 60, 70, 80, 100};
    
    // 创建TGraph对象
    TGraph *gmc = new TGraph();
    gmc->SetName("gmc");
    gmc->SetTitle("Resolution vs KE");
    gmc->GetXaxis()->SetTitle("KE [GeV]");
    gmc->GetYaxis()->SetTitle("Resolution (#sigma/KE)");
    
    TGraph *gcnn = new TGraph();
    gcnn->SetName("gcnn");
    gcnn->SetTitle("Resolution vs KE");
    gcnn->GetXaxis()->SetTitle("KE [GeV]");
    gcnn->GetYaxis()->SetTitle("Resolution (#sigma/KE)");
    
    TGraph *gcalopart = new TGraph();
    gcalopart->SetName("gcalopart");
    gcalopart->SetTitle("Resolution vs KE");
    gcalopart->GetXaxis()->SetTitle("KE [GeV]");
    gcalopart->GetYaxis()->SetTitle("Resolution (#sigma/KE)");
    
    TGraph *gparnet = new TGraph();
    gparnet->SetName("gparnet");
    gparnet->SetTitle("Resolution vs KE");
    gparnet->GetXaxis()->SetTitle("KE [GeV]");
    gparnet->GetYaxis()->SetTitle("Resolution (#sigma/KE)");
    
    // 从每个直方图计算分辨率
    for(int i = 0; i < energy_list.size(); i++){
        int e = energy_list[i];
        double true_energy_mev = double(e) * 1000.0;  // 转换为MeV
        
        // MC: 使用FWHM/2.35/fitted_mean计算分辨率
        TH1D *h_mc = (TH1D*)f->Get(Form("h%i", e));
        if(!h_mc){
            std::cout << "Warning: Cannot find h" << e << " in MC file" << std::endl;
        } else if(h_mc->GetEntries() <= 10){
            std::cout << "Warning: MC histogram h" << e << " has only " << h_mc->GetEntries() << " entries" << std::endl;
        } else {
            double resolution_mc = calculateResolution(h_mc, true_energy_mev);
            if(resolution_mc > 0){
                gmc->SetPoint(gmc->GetN(), double(e), resolution_mc);
                std::cout << "MC: E=" << e << " GeV, Resolution=" << resolution_mc << std::endl;
            }
        }
        
        // CNN: 使用高斯拟合计算分辨率
        TH1D *h_cnn = (TH1D*)fcnn->Get(Form("h%i", e));
        if(h_cnn && h_cnn->GetEntries() > 10){
            double resolution_cnn = calculateResolution(h_cnn, true_energy_mev);
            if(resolution_cnn > 0){
                gcnn->SetPoint(gcnn->GetN(), double(e), resolution_cnn);
            }
        }
        
        // CaloParT: 使用高斯拟合计算分辨率
        TH1D *h_calopart = (TH1D*)fcalopart->Get(Form("h%i", e));
        if(h_calopart && h_calopart->GetEntries() > 10){
            double resolution_calopart = calculateResolution(h_calopart, true_energy_mev);
            if(resolution_calopart > 0){
                gcalopart->SetPoint(gcalopart->GetN(), double(e), resolution_calopart);
            }
        }
        
        // ParNet: 使用高斯拟合计算分辨率
        TH1D *h_parnet = (TH1D*)fparnet->Get(Form("h%i", e));
        if(h_parnet && h_parnet->GetEntries() > 10){
            double resolution_parnet = calculateResolution(h_parnet, true_energy_mev);
            if(resolution_parnet > 0){
                gparnet->SetPoint(gparnet->GetN(), double(e), resolution_parnet);
            }
        }
    }
    
    // Create canvas with two pads
    TCanvas *c = new TCanvas("c", "Residual Plot", 768, 1024);
    
    // Upper pad
    TPad *pad1 = new TPad("pad1", "pad1", 0, 0.3, 1, 1.0);
    pad1->SetBottomMargin(0.02);
    pad1->SetTopMargin(0.08);
    pad1->SetLeftMargin(0.12);
    pad1->SetRightMargin(0.05);
    pad1->Draw();
    pad1->cd();
    
    // Set up colors and styles
    gmc->SetLineColor(kBlack);
    gmc->SetMarkerColor(kBlack);
    gmc->SetMarkerStyle(20);
    gmc->SetLineWidth(2);
    
    gcnn->SetLineColor(kRed);
    gcnn->SetMarkerColor(kRed);
    gcnn->SetMarkerStyle(22);
    gcnn->SetLineWidth(2);

    gcalopart->SetLineColor(kGreen);
    gcalopart->SetMarkerColor(kGreen);
    gcalopart->SetMarkerStyle(23);
    gcalopart->SetLineWidth(2);

    gparnet->SetLineColor(kMagenta);
    gparnet->SetMarkerColor(kMagenta);
    gparnet->SetMarkerStyle(24);
    gparnet->SetLineWidth(2);
    
    // Draw in upper pad - 使用第一个有数据的图来设置坐标轴
    TGraph *first_graph = nullptr;
    if(gmc->GetN() > 0) first_graph = gmc;
    else if(gcnn->GetN() > 0) first_graph = gcnn;
    else if(gparnet->GetN() > 0) first_graph = gparnet;
    
    if(first_graph){
        first_graph->GetXaxis()->SetLabelSize(0);
        first_graph->GetXaxis()->SetTitleSize(0);
        first_graph->GetYaxis()->SetTitle("Resolution");
        first_graph->GetYaxis()->SetRangeUser(0.01,0.28);
        first_graph->GetXaxis()->SetRangeUser(0.,130.);
        first_graph->Draw("APL");
        
        // 绘制其他曲线
        if(gmc->GetN() > 0 && first_graph != gmc) gmc->Draw("PL SAME");
        if(gcnn->GetN() > 0 && first_graph != gcnn) gcnn->Draw("PL SAME");
        // if(gcalopart->GetN() > 0 && first_graph != gcalopart) gcalopart->Draw("PL SAME");
        if(gparnet->GetN() > 0 && first_graph != gparnet) gparnet->Draw("PL SAME");
    } else {
        std::cout << "Error: No data points found in any graph!" << std::endl;
    }
    
    // Create legend
    TLegend *leg1 = new TLegend(0.6, 0.65, 0.9, 0.9);
    leg1->SetBorderSize(0);
    leg1->SetFillStyle(0);
    if(gmc->GetN() > 0) leg1->AddEntry(gmc, "MC", "PL");
    if(gcnn->GetN() > 0) leg1->AddEntry(gcnn, "CNN", "PL");
    // if(gcalopart->GetN() > 0) leg1->AddEntry(gcalopart, "CaloParT", "PL");
    if(gparnet->GetN() > 0) leg1->AddEntry(gparnet, "ParNet", "PL");
    leg1->Draw();
    
    // Lower pad for relative difference
    c->cd();
    TPad *pad2 = new TPad("pad2", "relative error", 0, 0.0, 1, 0.3);
    pad2->SetTopMargin(0.02);
    pad2->SetBottomMargin(0.25);
    pad2->SetLeftMargin(0.12);
    pad2->SetRightMargin(0.05);
    pad2->SetGridx(1);
    pad2->SetGridy(1);
    pad2->Draw();
    pad2->cd();
    
    // Calculate relative differences (相对于MC)
    // Create graphs for relative differences
    TGraph *gcnn_diff = new TGraph();
    gcnn_diff->SetName("gcnn_diff");
    TGraph *gcalopart_diff = new TGraph();
    gcalopart_diff->SetName("gcalopart_diff");
    TGraph *gparnet_diff = new TGraph();
    gparnet_diff->SetName("gparnet_diff");
    
    // Calculate (y_model - y_mc) / y_mc for each x point
    // Match x values between graphs
    if(gmc->GetN() > 0){
        for (int i = 0; i < gmc->GetN(); i++) {
            double x, y_mc;
            gmc->GetPoint(i, x, y_mc);
            if(y_mc <= 0) continue;  // 避免除零
            
            // 查找CNN对应x值的点
            for(int j = 0; j < gcnn->GetN(); j++){
                double x_cnn, y_cnn;
                gcnn->GetPoint(j, x_cnn, y_cnn);
                if(TMath::Abs(x_cnn - x) < 0.1){
                    double diff_cnn = (y_cnn - y_mc) / y_mc;
                    gcnn_diff->SetPoint(gcnn_diff->GetN(), x, diff_cnn);
                    break;
                }
            }
            
            // 查找CaloParT对应x值的点
            for(int j = 0; j < gcalopart->GetN(); j++){
                double x_calopart, y_calopart;
                gcalopart->GetPoint(j, x_calopart, y_calopart);
                if(TMath::Abs(x_calopart - x) < 0.1){
                    double diff_calopart = (y_calopart - y_mc) / y_mc;
                    gcalopart_diff->SetPoint(gcalopart_diff->GetN(), x, diff_calopart);
                    break;
                }
            }
            
            // 查找ParNet对应x值的点
            for(int j = 0; j < gparnet->GetN(); j++){
                double x_parnet, y_parnet;
                gparnet->GetPoint(j, x_parnet, y_parnet);
                if(TMath::Abs(x_parnet - x) < 0.1){
                    double diff_parnet = (y_parnet - y_mc) / y_mc;
                    gparnet_diff->SetPoint(gparnet_diff->GetN(), x, diff_parnet);
                    break;
                }
            }
        }
    }
    
    // Style differences
    gcnn_diff->SetLineColor(kRed);
    gcnn_diff->SetMarkerColor(kRed);
    gcnn_diff->SetMarkerStyle(22);
    gcnn_diff->SetLineWidth(2);

    gcalopart_diff->SetLineColor(kGreen);
    gcalopart_diff->SetMarkerColor(kGreen);
    gcalopart_diff->SetMarkerStyle(23);
    gcalopart_diff->SetLineWidth(2);

    gparnet_diff->SetLineColor(kMagenta);
    gparnet_diff->SetMarkerColor(kMagenta);
    gparnet_diff->SetMarkerStyle(24);
    gparnet_diff->SetLineWidth(2);
    
    // Draw differences - 使用第一个有数据的图来设置坐标轴
    TGraph *first_diff_graph = nullptr;
    if(gcnn_diff->GetN() > 0) first_diff_graph = gcnn_diff;
    else if(gparnet_diff->GetN() > 0) first_diff_graph = gparnet_diff;
    
    if(first_diff_graph){
        first_diff_graph->GetXaxis()->SetTitle("Incident Energy [GeV]");
        first_diff_graph->GetYaxis()->SetTitle("Relative Difference");
        first_diff_graph->GetXaxis()->SetTitleSize(0.12);
        first_diff_graph->GetXaxis()->SetLabelSize(0.1);
        first_diff_graph->GetXaxis()->SetRangeUser(0.,130.);
        first_diff_graph->GetYaxis()->SetTitleSize(0.12);
        first_diff_graph->GetYaxis()->SetLabelSize(0.1);
        first_diff_graph->GetYaxis()->SetRangeUser(-0.5,0.1);
        first_diff_graph->Draw("APL");
        
        // 绘制其他相对误差曲线
        if(gcnn_diff->GetN() > 0 && first_diff_graph != gcnn_diff) gcnn_diff->Draw("PL SAME");
        // if(gcalopart_diff->GetN() > 0 && first_diff_graph != gcalopart_diff) gcalopart_diff->Draw("PL SAME");
        if(gparnet_diff->GetN() > 0 && first_diff_graph != gparnet_diff) gparnet_diff->Draw("PL SAME");
    }
    // Draw horizontal line at y=0
    TLine *line = new TLine(0, 0, 130, 0);
    line->SetLineStyle(2);
    line->SetLineColor(kBlack);
    line->Draw();
    
    // Update canvas
    c->cd();
    c->Update();
    c->SaveAs("reso.png");
    
    // Clean up
    f->Close();
    fcnn->Close();
    fcalopart->Close();
    fparnet->Close();
}

void draw_energy_mean(){
    TFile *f = TFile::Open("reso_mc.root","READ");
    TFile *fcnn = TFile::Open("reso_cnn.root","READ");
    TFile *fcalopart = TFile::Open("reso_calopart.root","READ");
    TFile *fparnet = TFile::Open("reso_parnet.root","READ");
    
    // 能量列表
    std::vector<int> energy_list = {5, 10, 20, 30, 40, 50, 60, 70, 80, 100};
    
    // 创建图形来存储均值和能量
    TGraph *gmc_mean = new TGraph();
    gmc_mean->SetName("gmc_mean");
    TGraph *gmc_raw = new TGraph();
    gmc_raw->SetName("gmc_raw");
    TGraph *gcnn_mean = new TGraph();
    gcnn_mean->SetName("gcnn_mean");
    TGraph *gcalopart_mean = new TGraph();
    gcalopart_mean->SetName("gcalopart_mean");
    TGraph *gparnet_mean = new TGraph();
    gparnet_mean->SetName("gparnet_mean");
    
    // 定义Gaussian拟合函数来确定MPV（Most Probable Value）
    auto fitGaussianAroundPeak = [](TH1D *hist, int fit_range_bins = 10) -> double {
        if(!hist || hist->GetEntries() < 10) return 0.0;
        
        // 找到最大值bin
        int max_bin = hist->GetMaximumBin();
        double max_x = hist->GetXaxis()->GetBinCenter(max_bin);
        double max_y = hist->GetBinContent(max_bin);
        
        // 确定拟合范围：最大值bin左右各fit_range_bins个bin
        int bin_low = max_bin - fit_range_bins;
        int bin_high = max_bin + fit_range_bins;
        
        // 确保范围在有效范围内
        bin_low = TMath::Max(1, bin_low);
        bin_high = TMath::Min(hist->GetNbinsX(), bin_high);
        
        // 获取拟合范围的x值
        double x_low = hist->GetXaxis()->GetBinLowEdge(bin_low);
        double x_high = hist->GetXaxis()->GetBinUpEdge(bin_high);
        
        // 创建高斯拟合函数
        TF1 *gaus_fit = new TF1("gaus_fit", "gaus", x_low, x_high);
        
        // 设置初始参数：均值在最大值位置，标准差估计为bin宽度的几倍
        double bin_width = hist->GetXaxis()->GetBinWidth(max_bin);
        gaus_fit->SetParameter(0, max_y);  // 幅度
        gaus_fit->SetParameter(1, max_x);  // 均值（MPV）
        gaus_fit->SetParameter(2, bin_width * 3.0);  // 标准差
        
        // 设置参数范围
        gaus_fit->SetParLimits(0, max_y * 0.1, max_y * 2.0);  // 幅度范围
        gaus_fit->SetParLimits(1, x_low, x_high);  // 均值范围
        gaus_fit->SetParLimits(2, bin_width * 0.5, bin_width * 10.0);  // 标准差范围
        
        // 执行拟合（Q=quiet, R=range, N=no draw, 0=no print）
        int fit_status = hist->Fit(gaus_fit, "QRN0", "", x_low, x_high);
        
        // 获取拟合结果
        double mpv = 0.0;
        if(fit_status == 0 || fit_status == 4000){  // 0表示成功，4000表示收敛
            mpv = gaus_fit->GetParameter(1);  // 高斯函数的均值就是MPV
        } else {
            // 如果拟合失败，回退到使用最大值bin的中心
            mpv = max_x;
        }
        
        delete gaus_fit;
        return mpv;
    };
    
    // 读取每个能量的直方图并计算均值
    for(int i = 0; i < energy_list.size(); i++){
        int e = energy_list[i];
        double true_energy = double(e);  // 真实能量 [GeV]
        
        // 读取MC直方图
        TH1D *h_mc = (TH1D*)f->Get(Form("h%i", e));
        if(!h_mc){
            std::cout << "Warning: Cannot find h" << e << " in MC file" << std::endl;
            continue;
        }
        // 使用高斯拟合确定MPV [MeV]，然后转换为GeV
        double mean_mc = fitGaussianAroundPeak(h_mc, 10) / 1000.0;  // 转换为GeV
        gmc_mean->SetPoint(gmc_mean->GetN(), true_energy, mean_mc);
        
        // Raw MC: 使用最大值bin的方式（保持原有逻辑）
        int max_bin_mc = h_mc->GetMaximumBin();
        double mean_mc_raw = h_mc->GetXaxis()->GetBinCenter(max_bin_mc) * 64. / 1000.0;  // 转换为GeV
        gmc_raw->SetPoint(gmc_raw->GetN(), true_energy, mean_mc_raw);
        
        // 读取CNN直方图
        TH1D *h_cnn = (TH1D*)fcnn->Get(Form("h%i", e));
        if(h_cnn){
            double mean_cnn = fitGaussianAroundPeak(h_cnn, 10) / 1000.0;  // 转换为GeV
            gcnn_mean->SetPoint(gcnn_mean->GetN(), true_energy, mean_cnn);
        }
        
        // 读取CaloParT直方图
        TH1D *h_calopart = (TH1D*)fcalopart->Get(Form("h%i", e));
        if(h_calopart){
            double mean_calopart = fitGaussianAroundPeak(h_calopart, 10) / 1000.0;  // 转换为GeV
            gcalopart_mean->SetPoint(gcalopart_mean->GetN(), true_energy, mean_calopart);
        }
        
        // 读取ParNet直方图
        TH1D *h_parnet = (TH1D*)fparnet->Get(Form("h%i", e));
        if(h_parnet){
            double mean_parnet = fitGaussianAroundPeak(h_parnet, 10) / 1000.0;  // 转换为GeV
            gparnet_mean->SetPoint(gparnet_mean->GetN(), true_energy, mean_parnet);
        }
    }
    
    // Create canvas with two pads
    TCanvas *c = new TCanvas("c_mean", "Peak Energy Plot", 768, 1024);
    
    // Upper pad
    TPad *pad1 = new TPad("pad1", "pad1", 0, 0.3, 1, 1.0);
    pad1->SetBottomMargin(0.02);
    pad1->SetTopMargin(0.08);
    pad1->SetLeftMargin(0.12);
    pad1->SetRightMargin(0.05);
    pad1->Draw();
    pad1->cd();
    
    // Set up colors and styles
    gmc_mean->SetLineColor(kBlack);
    gmc_mean->SetMarkerColor(kBlack);
    gmc_mean->SetMarkerStyle(20);
    gmc_mean->SetLineWidth(2);
    
    gmc_raw->SetLineColor(kGray+2);
    gmc_raw->SetMarkerColor(kGray+2);
    gmc_raw->SetMarkerStyle(25);
    gmc_raw->SetLineWidth(2);
    gmc_raw->SetLineStyle(2);  // 虚线
    
    gcnn_mean->SetLineColor(kRed);
    gcnn_mean->SetMarkerColor(kRed);
    gcnn_mean->SetMarkerStyle(22);
    gcnn_mean->SetLineWidth(2);
    
    gcalopart_mean->SetLineColor(kGreen);
    gcalopart_mean->SetMarkerColor(kGreen);
    gcalopart_mean->SetMarkerStyle(23);
    gcalopart_mean->SetLineWidth(2);

    gparnet_mean->SetLineColor(kMagenta);
    gparnet_mean->SetMarkerColor(kMagenta);
    gparnet_mean->SetMarkerStyle(24);
    gparnet_mean->SetLineWidth(2);
    
    // Draw in upper pad - 不画MC曲线
    // 使用第一个非空图形来设置坐标轴
    TGraph *first_graph = nullptr;
    if(gcnn_mean->GetN() > 0) first_graph = gcnn_mean;
    else if(gcalopart_mean->GetN() > 0) first_graph = gcalopart_mean;
    else if(gparnet_mean->GetN() > 0) first_graph = gparnet_mean;
    
    if(first_graph){
        first_graph->GetXaxis()->SetLabelSize(0);
        first_graph->GetXaxis()->SetTitleSize(0);
        first_graph->GetYaxis()->SetTitle("Predicted Energy Peak [GeV]");
        first_graph->GetXaxis()->SetRangeUser(0.,130.);
        // 设置Y轴范围，留出一些边距
        double ymin = 0.;
        double ymax = 130.;
        first_graph->GetYaxis()->SetRangeUser(ymin, ymax);
        first_graph->Draw("APL");
        
        // 绘制其他模型曲线
        if(gmc_raw->GetN() > 0) gmc_raw->Draw("PL SAME");
        if(gcnn_mean->GetN() > 0 && first_graph != gcnn_mean) gcnn_mean->Draw("PL SAME");
        // if(gcalopart_mean->GetN() > 0 && first_graph != gcalopart_mean) gcalopart_mean->Draw("PL SAME");
        if(gparnet_mean->GetN() > 0 && first_graph != gparnet_mean) gparnet_mean->Draw("PL SAME");
    }
    
    // Draw diagonal line (y = x) as reference
    TLine *diagonal = new TLine(0, 0, 130, 130);
    diagonal->SetLineStyle(2);
    diagonal->SetLineColor(kGray);
    diagonal->Draw();
    
    // Create legend - 包含Raw MC
    TLegend *leg1 = new TLegend(0.6, 0.65, 0.9, 0.9);
    leg1->SetBorderSize(0);
    leg1->SetFillStyle(0);
    if(gmc_raw->GetN() > 0) leg1->AddEntry(gmc_raw, "Raw MC", "PL");
    if(gcnn_mean->GetN() > 0) leg1->AddEntry(gcnn_mean, "CNN", "PL");
    // if(gcalopart_mean->GetN() > 0) leg1->AddEntry(gcalopart_mean, "CaloParT", "PL");
    if(gparnet_mean->GetN() > 0) leg1->AddEntry(gparnet_mean, "ParNet", "PL");
    leg1->Draw();
    
    // Lower pad for relative difference
    c->cd();
    TPad *pad2 = new TPad("pad2", "relative error", 0, 0.0, 1, 0.3);
    pad2->SetTopMargin(0.02);
    pad2->SetBottomMargin(0.25);
    pad2->SetLeftMargin(0.12);
    pad2->SetRightMargin(0.05);
    pad2->SetGridx(1);
    pad2->SetGridy(1);
    pad2->Draw();
    pad2->cd();
    
    // Calculate relative differences: (peak_predicted - true_energy) / true_energy
    // 使用能量列表来计算相对误差（peak是最大值处的x值）
    TGraph *gmc_raw_diff = new TGraph();
    gmc_raw_diff->SetName("gmc_raw_diff");
    TGraph *gcnn_diff = new TGraph();
    gcnn_diff->SetName("gcnn_diff");
    TGraph *gcalopart_diff = new TGraph();
    gcalopart_diff->SetName("gcalopart_diff");
    TGraph *gparnet_diff = new TGraph();
    gparnet_diff->SetName("gparnet_diff");
    
    // 计算每个能量点的预测峰值相对于真实值的相对误差（峰值是最大值处的x值）
    for(int i = 0; i < energy_list.size(); i++){
        double true_energy = double(energy_list[i]);  // 真实能量 [GeV]
        if(true_energy <= 0) continue;  // 避免除零
        
        // Raw MC相对误差: (peak_mc_raw - true_energy) / true_energy
        for(int j = 0; j < gmc_raw->GetN(); j++){
            double x_mc_raw, y_mc_raw;
            gmc_raw->GetPoint(j, x_mc_raw, y_mc_raw);
            if(TMath::Abs(x_mc_raw - true_energy) < 0.1){  // 匹配能量点
                double diff_mc_raw = (y_mc_raw - true_energy) / true_energy;
                gmc_raw_diff->SetPoint(gmc_raw_diff->GetN(), true_energy, diff_mc_raw);
                break;
            }
        }
        
        // CNN相对误差: (peak_cnn - true_energy) / true_energy
        for(int j = 0; j < gcnn_mean->GetN(); j++){
            double x_cnn, y_cnn;
            gcnn_mean->GetPoint(j, x_cnn, y_cnn);
            if(TMath::Abs(x_cnn - true_energy) < 0.1){
                double diff_cnn = (y_cnn - true_energy) / true_energy;
                gcnn_diff->SetPoint(gcnn_diff->GetN(), true_energy, diff_cnn);
                break;
            }
        }
        
        // CaloParT相对误差: (peak_calopart - true_energy) / true_energy
        for(int j = 0; j < gcalopart_mean->GetN(); j++){
            double x_calopart, y_calopart;
            gcalopart_mean->GetPoint(j, x_calopart, y_calopart);
            if(TMath::Abs(x_calopart - true_energy) < 0.1){
                double diff_calopart = (y_calopart - true_energy) / true_energy;
                gcalopart_diff->SetPoint(gcalopart_diff->GetN(), true_energy, diff_calopart);
                break;
            }
        }
        
        // ParNet相对误差: (peak_parnet - true_energy) / true_energy
        for(int j = 0; j < gparnet_mean->GetN(); j++){
            double x_parnet, y_parnet;
            gparnet_mean->GetPoint(j, x_parnet, y_parnet);
            if(TMath::Abs(x_parnet - true_energy) < 0.1){
                double diff_parnet = (y_parnet - true_energy) / true_energy;
                gparnet_diff->SetPoint(gparnet_diff->GetN(), true_energy, diff_parnet);
                break;
            }
        }
    }
    
    // Style differences
    gmc_raw_diff->SetLineColor(kGray+2);
    gmc_raw_diff->SetMarkerColor(kGray+2);
    gmc_raw_diff->SetMarkerStyle(25);
    gmc_raw_diff->SetLineWidth(2);
    gmc_raw_diff->SetLineStyle(2);  // 虚线
    
    // Style differences
    gcnn_diff->SetLineColor(kRed);
    gcnn_diff->SetMarkerColor(kRed);
    gcnn_diff->SetMarkerStyle(22);
    gcnn_diff->SetLineWidth(2);
    
    gcalopart_diff->SetLineColor(kGreen);
    gcalopart_diff->SetMarkerColor(kGreen);
    gcalopart_diff->SetMarkerStyle(23);
    gcalopart_diff->SetLineWidth(2);

    gparnet_diff->SetLineColor(kMagenta);
    gparnet_diff->SetMarkerColor(kMagenta);
    gparnet_diff->SetMarkerStyle(24);
    gparnet_diff->SetLineWidth(2);
    
    // Draw differences
    if(gcnn_diff->GetN() > 0){
        gcnn_diff->GetXaxis()->SetTitle("True Energy [GeV]");
        gcnn_diff->GetYaxis()->SetTitle("Relative Difference");
        gcnn_diff->GetXaxis()->SetTitleSize(0.12);
        gcnn_diff->GetXaxis()->SetLabelSize(0.1);
        gcnn_diff->GetXaxis()->SetRangeUser(0.,130.);
        gcnn_diff->GetYaxis()->SetTitleSize(0.12);
        gcnn_diff->GetYaxis()->SetLabelSize(0.1);
        gcnn_diff->GetYaxis()->SetRangeUser(-0.1,0.045);
        gcnn_diff->Draw("APL");
        if(gmc_raw_diff->GetN() > 0) gmc_raw_diff->Draw("PL SAME");
        // gcalopart_diff->Draw("PL SAME");
        gparnet_diff->Draw("PL SAME");
    }
    
    // Draw horizontal line at y=0
    TLine *line = new TLine(0, 0, 130, 0);
    line->SetLineStyle(2);
    line->SetLineColor(kBlack);
    line->Draw();
    
    // Update canvas
    c->cd();
    c->Update();
    c->SaveAs("Linearity.png");
    
    // Clean up
    f->Close();
    fcnn->Close();
    fcalopart->Close();
    fparnet->Close();
}

void draw(){
    draw_residual();
    draw_energy_mean();
}