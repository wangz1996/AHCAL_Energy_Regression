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
        double y1 = h->GetBinContent(left_bin-1);      // > half_max
        double y2 = h->GetBinContent(left_bin);  // <= half_max
        if (y2 != y1) {  // 避免除零
            double x1 = h->GetBinCenter(left_bin-1);
            double x2 = h->GetBinCenter(left_bin);
            left_edge = x1 + (x2 - x1) * (half_max - y1) / (y2 - y1);
        } else {
            left_edge = h->GetBinCenter(left_bin-1);
        }
    } else {
        left_edge = h->GetBinLowEdge(left_bin);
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
    TFile *fmlp = TFile::Open("reso_mlp.root","READ");
    TFile *fcnn = TFile::Open("reso_cnn.root","READ");
    TFile *fparnet = TFile::Open("reso_parnet.root","READ");
    
    // 能量列表
    std::vector<int> energy_list = {5, 10, 20, 30, 40, 50, 60, 70, 80, 100};
    
    // 创建TGraph来存储分辨率
    TGraph *gmc = new TGraph();
    gmc->SetName("gmc");
    TGraph *gmlp = new TGraph();
    gmlp->SetName("gmlp");
    TGraph *gcnn = new TGraph();
    gcnn->SetName("gcnn");
    TGraph *gparnet = new TGraph();
    gparnet->SetName("gparnet");
    
    // 从直方图计算分辨率
    for(int i = 0; i < energy_list.size(); i++){
        int e = energy_list[i];
        double true_energy_mev = double(e) * 1000.0;  // 转换为MeV
        
        // MC分辨率
        TH1D *h_mc = (TH1D*)f->Get(Form("h%i", e));
        if(h_mc && h_mc->GetEntries() >= 10){
            double resolution_mc = calculateResolution(h_mc, true_energy_mev);
            if(resolution_mc > 0){
                gmc->SetPoint(gmc->GetN(), double(e), resolution_mc);
            }
        }
        
        // MLP分辨率
        TH1D *h_mlp = (TH1D*)fmlp->Get(Form("h%i", e));
        if(h_mlp && h_mlp->GetEntries() >= 10){
            double resolution_mlp = calculateResolution(h_mlp, true_energy_mev);
            if(resolution_mlp > 0){
                gmlp->SetPoint(gmlp->GetN(), double(e), resolution_mlp);
            }
        }
        
        // CNN分辨率
        TH1D *h_cnn = (TH1D*)fcnn->Get(Form("h%i", e));
        if(h_cnn && h_cnn->GetEntries() >= 10){
            double resolution_cnn = calculateResolution(h_cnn, true_energy_mev);
            if(resolution_cnn > 0){
                gcnn->SetPoint(gcnn->GetN(), double(e), resolution_cnn);
            }
        }
        
        // ParNet分辨率
        TH1D *h_parnet = (TH1D*)fparnet->Get(Form("h%i", e));
        if(h_parnet && h_parnet->GetEntries() >= 10){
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
    pad1->SetGridx(1);
    pad1->SetGridy(1);
    pad1->Draw();
    pad1->cd();
    
    // Set up colors and styles
    gmc->SetLineColor(kBlack);
    gmc->SetMarkerColor(kBlack);
    gmc->SetMarkerStyle(20);
    gmc->SetLineWidth(2);
    
    gmlp->SetLineColor(kBlue);
    gmlp->SetMarkerColor(kBlue);
    gmlp->SetMarkerStyle(21);
    gmlp->SetLineWidth(2);

    gcnn->SetLineColor(kRed);
    gcnn->SetMarkerColor(kRed);
    gcnn->SetMarkerStyle(22);
    gcnn->SetLineWidth(2);

    gparnet->SetLineColor(kMagenta);
    gparnet->SetMarkerColor(kMagenta);
    gparnet->SetMarkerStyle(24);
    gparnet->SetLineWidth(2);
    
    // Draw in upper pad - 找到第一个非空图形来设置坐标轴
    TGraph *first_graph = nullptr;
    if(gmc->GetN() > 0) first_graph = gmc;
    else if(gmlp->GetN() > 0) first_graph = gmlp;
    else if(gcnn->GetN() > 0) first_graph = gcnn;
    else if(gparnet->GetN() > 0) first_graph = gparnet;
    
    if(first_graph){
        first_graph->GetXaxis()->SetLabelSize(0);
        first_graph->GetXaxis()->SetTitleSize(0);
        first_graph->GetYaxis()->SetTitle("Resolution");
        first_graph->GetXaxis()->SetRangeUser(0., 130.);
        first_graph->GetYaxis()->SetRangeUser(0.01, 0.28);
        first_graph->Draw("APL");
        
        // 绘制其他曲线
        if(gmc->GetN() > 0 && first_graph != gmc) gmc->Draw("PL SAME");
        if(gmlp->GetN() > 0 && first_graph != gmlp) gmlp->Draw("PL SAME");
        if(gcnn->GetN() > 0 && first_graph != gcnn) gcnn->Draw("PL SAME");
        if(gparnet->GetN() > 0 && first_graph != gparnet) gparnet->Draw("PL SAME");
    }
    
    // Create legend
    TLegend *leg1 = new TLegend(0.6, 0.65, 0.9, 0.9);
    leg1->SetBorderSize(0);
    leg1->SetFillStyle(0);
    if(gmc->GetN() > 0) leg1->AddEntry(gmc, "MC", "PL");
    if(gmlp->GetN() > 0) leg1->AddEntry(gmlp, "MLP", "PL");
    if(gcnn->GetN() > 0) leg1->AddEntry(gcnn, "CNN", "PL");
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
    
    // Calculate relative differences
    // Create graphs for relative differences
    TGraph *gmlp_diff = new TGraph();
    gmlp_diff->SetName("gmlp_diff");
    TGraph *gcnn_diff = new TGraph();
    gcnn_diff->SetName("gcnn_diff");
    TGraph *gparnet_diff = new TGraph();
    gparnet_diff->SetName("gparnet_diff");
    
    // Calculate (y_model - y_mc) / y_mc for each x point
    // 遍历MC图形的所有点，找到其他图形中相同x值的点
    for (int i = 0; i < gmc->GetN(); i++) {
        double x_mc, y_mc;
        gmc->GetPoint(i, x_mc, y_mc);
        
        if(y_mc <= 0) continue;  // 避免除零
        
        // MLP相对差异
        for(int j = 0; j < gmlp->GetN(); j++){
            double x_mlp, y_mlp;
            gmlp->GetPoint(j, x_mlp, y_mlp);
            if(TMath::Abs(x_mlp - x_mc) < 0.1){  // 匹配x值
                double diff_mlp = (y_mlp - y_mc) / y_mc;
                gmlp_diff->SetPoint(gmlp_diff->GetN(), x_mc, diff_mlp);
                break;
            }
        }
        
        // CNN相对差异
        for(int j = 0; j < gcnn->GetN(); j++){
            double x_cnn, y_cnn;
            gcnn->GetPoint(j, x_cnn, y_cnn);
            if(TMath::Abs(x_cnn - x_mc) < 0.1){  // 匹配x值
                double diff_cnn = (y_cnn - y_mc) / y_mc;
                gcnn_diff->SetPoint(gcnn_diff->GetN(), x_mc, diff_cnn);
                break;
            }
        }
        
        // ParNet相对差异
        for(int j = 0; j < gparnet->GetN(); j++){
            double x_parnet, y_parnet;
            gparnet->GetPoint(j, x_parnet, y_parnet);
            if(TMath::Abs(x_parnet - x_mc) < 0.1){  // 匹配x值
                double diff_parnet = (y_parnet - y_mc) / y_mc;
                gparnet_diff->SetPoint(gparnet_diff->GetN(), x_mc, diff_parnet);
                break;
            }
        }
    }
    
    // Style differences
    gmlp_diff->SetLineColor(kBlue);
    gmlp_diff->SetMarkerColor(kBlue);
    gmlp_diff->SetMarkerStyle(21);
    gmlp_diff->SetLineWidth(2);

    gcnn_diff->SetLineColor(kRed);
    gcnn_diff->SetMarkerColor(kRed);
    gcnn_diff->SetMarkerStyle(22);
    gcnn_diff->SetLineWidth(2);

    gparnet_diff->SetLineColor(kMagenta);
    gparnet_diff->SetMarkerColor(kMagenta);
    gparnet_diff->SetMarkerStyle(24);
    gparnet_diff->SetLineWidth(2);
    
    // Draw differences - 找到第一个非空图形来设置坐标轴
    TGraph *first_diff_graph = nullptr;
    if(gmlp_diff->GetN() > 0) first_diff_graph = gmlp_diff;
    else if(gcnn_diff->GetN() > 0) first_diff_graph = gcnn_diff;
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
        
        // 绘制其他差异曲线
        if(gmlp_diff->GetN() > 0 && first_diff_graph != gmlp_diff) gmlp_diff->Draw("PL SAME");
        if(gcnn_diff->GetN() > 0 && first_diff_graph != gcnn_diff) gcnn_diff->Draw("PL SAME");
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
    fmlp->Close();
    fcnn->Close();
    fparnet->Close();
}

void draw_energy_mean(){
    TFile *f = TFile::Open("reso_mc.root","READ");
    TFile *fmlp = TFile::Open("reso_mlp.root","READ");
    TFile *fcnn = TFile::Open("reso_cnn.root","READ");
    TFile *fparnet = TFile::Open("reso_parnet.root","READ");
    
    // 能量列表
    std::vector<int> energy_list = {5, 10,20, 30, 40, 50, 60, 70, 80, 100};
    
    // 创建图形来存储均值和能量
    TGraph *gmc_mean = new TGraph();
    gmc_mean->SetName("gmc_mean");
    TGraph *gmc_raw = new TGraph();
    gmc_raw->SetName("gmc_raw");
    TGraph *gmlp_mean = new TGraph();
    gmlp_mean->SetName("gmlp_mean");
    TGraph *gcnn_mean = new TGraph();
    gcnn_mean->SetName("gcnn_mean");
    TGraph *gparnet_mean = new TGraph();
    gparnet_mean->SetName("gparnet_mean");
    
    // 辅助函数：在最大值附近进行高斯拟合来确定MPV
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
        
        // 执行拟合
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
        
        // 读取MLP直方图
        TH1D *h_mlp = (TH1D*)fmlp->Get(Form("h%i", e));
        if(h_mlp){
            double mean_mlp = fitGaussianAroundPeak(h_mlp, 10) / 1000.0;  // 转换为GeV
            gmlp_mean->SetPoint(gmlp_mean->GetN(), true_energy, mean_mlp);
        }
        
        // 读取CNN直方图
        TH1D *h_cnn = (TH1D*)fcnn->Get(Form("h%i", e));
        if(h_cnn){
            double mean_cnn = fitGaussianAroundPeak(h_cnn, 10) / 1000.0;  // 转换为GeV
            gcnn_mean->SetPoint(gcnn_mean->GetN(), true_energy, mean_cnn);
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
    pad1->SetGridx(1);
    pad1->SetGridy(1);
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
    
    gmlp_mean->SetLineColor(kBlue);
    gmlp_mean->SetMarkerColor(kBlue);
    gmlp_mean->SetMarkerStyle(21);
    gmlp_mean->SetLineWidth(2);
    
    gcnn_mean->SetLineColor(kRed);
    gcnn_mean->SetMarkerColor(kRed);
    gcnn_mean->SetMarkerStyle(22);
    gcnn_mean->SetLineWidth(2);

    gparnet_mean->SetLineColor(kMagenta);
    gparnet_mean->SetMarkerColor(kMagenta);
    gparnet_mean->SetMarkerStyle(24);
    gparnet_mean->SetLineWidth(2);
    
    // Draw in upper pad - 不画MC曲线
    // 使用第一个非空图形来设置坐标轴
    TGraph *first_graph = nullptr;
    if(gmlp_mean->GetN() > 0) first_graph = gmlp_mean;
    else if(gcnn_mean->GetN() > 0) first_graph = gcnn_mean;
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
        if(gmlp_mean->GetN() > 0 && first_graph != gmlp_mean) gmlp_mean->Draw("PL SAME");
        if(gcnn_mean->GetN() > 0 && first_graph != gcnn_mean) gcnn_mean->Draw("PL SAME");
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
    if(gmlp_mean->GetN() > 0) leg1->AddEntry(gmlp_mean, "MLP", "PL");
    if(gcnn_mean->GetN() > 0) leg1->AddEntry(gcnn_mean, "CNN", "PL");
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
    TGraph *gmlp_diff = new TGraph();
    gmlp_diff->SetName("gmlp_diff");
    TGraph *gcnn_diff = new TGraph();
    gcnn_diff->SetName("gcnn_diff");
    TGraph *gparnet_diff = new TGraph();
    gparnet_diff->SetName("gparnet_diff");
    
    // 计算相对误差：直接遍历graph的点，用x值作为true_energy，y值作为预测值
    // Raw MC相对误差: (predicted - true) / true
    for(int i = 0; i < gmc_raw->GetN(); i++){
        double x, y;
        gmc_raw->GetPoint(i, x, y);
        if(x > 0){  // 避免除零
            double diff = (y - x) / x;
            gmc_raw_diff->SetPoint(gmc_raw_diff->GetN(), x, diff);
        }
    }
    
    // MLP相对误差: (predicted - true) / true
    for(int i = 0; i < gmlp_mean->GetN(); i++){
        double x, y;
        gmlp_mean->GetPoint(i, x, y);
        if(x > 0){  // 避免除零
            double diff = (y - x) / x;
            gmlp_diff->SetPoint(gmlp_diff->GetN(), x, diff);
        }
    }
    
    // CNN相对误差: (predicted - true) / true
    for(int i = 0; i < gcnn_mean->GetN(); i++){
        double x, y;
        gcnn_mean->GetPoint(i, x, y);
        if(x > 0){  // 避免除零
            double diff = (y - x) / x;
            gcnn_diff->SetPoint(gcnn_diff->GetN(), x, diff);
        }
    }
    
    // ParNet相对误差: (predicted - true) / true
    for(int i = 0; i < gparnet_mean->GetN(); i++){
        double x, y;
        gparnet_mean->GetPoint(i, x, y);
        if(x > 0){  // 避免除零
            double diff = (y - x) / x;
            gparnet_diff->SetPoint(gparnet_diff->GetN(), x, diff);
        }
    }
    
    // Style differences
    gmc_raw_diff->SetLineColor(kGray+2);
    gmc_raw_diff->SetMarkerColor(kGray+2);
    gmc_raw_diff->SetMarkerStyle(25);
    gmc_raw_diff->SetLineWidth(2);
    gmc_raw_diff->SetLineStyle(2);  // 虚线
    
    gmlp_diff->SetLineColor(kBlue);
    gmlp_diff->SetMarkerColor(kBlue);
    gmlp_diff->SetMarkerStyle(21);
    gmlp_diff->SetLineWidth(2);
    
    gcnn_diff->SetLineColor(kRed);
    gcnn_diff->SetMarkerColor(kRed);
    gcnn_diff->SetMarkerStyle(22);
    gcnn_diff->SetLineWidth(2);

    gparnet_diff->SetLineColor(kMagenta);
    gparnet_diff->SetMarkerColor(kMagenta);
    gparnet_diff->SetMarkerStyle(24);
    gparnet_diff->SetLineWidth(2);
    
    // Draw differences
    if(gmlp_diff->GetN() > 0){
        gmlp_diff->GetXaxis()->SetTitle("True Energy [GeV]");
        gmlp_diff->GetYaxis()->SetTitle("Relative Difference");
        gmlp_diff->GetXaxis()->SetTitleSize(0.12);
        gmlp_diff->GetXaxis()->SetLabelSize(0.1);
        gmlp_diff->GetXaxis()->SetRangeUser(0.,130.);
        gmlp_diff->GetYaxis()->SetTitleSize(0.12);
        gmlp_diff->GetYaxis()->SetLabelSize(0.1);
        gmlp_diff->GetYaxis()->SetRangeUser(-0.1,0.05);
        gmlp_diff->Draw("APL");
        if(gmc_raw_diff->GetN() > 0) gmc_raw_diff->Draw("PL SAME");
        gcnn_diff->Draw("PL SAME");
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
    fmlp->Close();
    fcnn->Close();
    fparnet->Close();
}

void draw(){
    draw_residual();
    draw_energy_mean();
}