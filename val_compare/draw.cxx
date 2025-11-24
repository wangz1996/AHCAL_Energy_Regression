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
    // Layer level models
    TFile *f = TFile::Open("mc.root","READ");
    TFile *flayer_mlp = TFile::Open("layer_mlp.root","READ");
    TFile *flayer_cnn = TFile::Open("layer_cnn.root","READ");
    TFile *flayer_parnet = TFile::Open("layer_parnet.root","READ");
    
    // Hit level models
    TFile *fhit_cnn = TFile::Open("hit_cnn.root","READ");
    TFile *fhit_parnet = TFile::Open("hit_parnet.root","READ");
    
    // 能量列表
    std::vector<int> energy_list = {5, 10, 20, 30, 40, 50, 60, 70, 80, 100};
    
    // 创建TGraph对象
    TGraph *gmc = new TGraph();
    gmc->SetName("gmc");
    gmc->SetTitle("Resolution vs KE");
    gmc->GetXaxis()->SetTitle("KE [GeV]");
    gmc->GetYaxis()->SetTitle("Resolution (#sigma/KE)");
    
    // Layer level graphs
    TGraph *glayer_mlp = new TGraph();
    glayer_mlp->SetName("glayer_mlp");
    glayer_mlp->SetTitle("Resolution vs KE");
    glayer_mlp->GetXaxis()->SetTitle("KE [GeV]");
    glayer_mlp->GetYaxis()->SetTitle("Resolution (#sigma/KE)");
    
    TGraph *glayer_cnn = new TGraph();
    glayer_cnn->SetName("glayer_cnn");
    glayer_cnn->SetTitle("Resolution vs KE");
    glayer_cnn->GetXaxis()->SetTitle("KE [GeV]");
    glayer_cnn->GetYaxis()->SetTitle("Resolution (#sigma/KE)");
    
    TGraph *glayer_parnet = new TGraph();
    glayer_parnet->SetName("glayer_parnet");
    glayer_parnet->SetTitle("Resolution vs KE");
    glayer_parnet->GetXaxis()->SetTitle("KE [GeV]");
    glayer_parnet->GetYaxis()->SetTitle("Resolution (#sigma/KE)");
    
    // Hit level graphs
    TGraph *ghit_cnn = new TGraph();
    ghit_cnn->SetName("ghit_cnn");
    ghit_cnn->SetTitle("Resolution vs KE");
    ghit_cnn->GetXaxis()->SetTitle("KE [GeV]");
    ghit_cnn->GetYaxis()->SetTitle("Resolution (#sigma/KE)");
    
    TGraph *ghit_parnet = new TGraph();
    ghit_parnet->SetName("ghit_parnet");
    ghit_parnet->SetTitle("Resolution vs KE");
    ghit_parnet->GetXaxis()->SetTitle("KE [GeV]");
    ghit_parnet->GetYaxis()->SetTitle("Resolution (#sigma/KE)");
    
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
            }
        }
        
        // Layer level models: 使用高斯拟合计算分辨率
        TH1D *h_layer_mlp = (TH1D*)flayer_mlp->Get(Form("h%i", e));
        if(h_layer_mlp && h_layer_mlp->GetEntries() > 10){
            double resolution_layer_mlp = calculateResolution(h_layer_mlp, true_energy_mev);
            if(resolution_layer_mlp > 0){
                glayer_mlp->SetPoint(glayer_mlp->GetN(), double(e), resolution_layer_mlp);
            }
        }
        
        TH1D *h_layer_cnn = (TH1D*)flayer_cnn->Get(Form("h%i", e));
        if(h_layer_cnn && h_layer_cnn->GetEntries() > 10){
            double resolution_layer_cnn = calculateResolution(h_layer_cnn, true_energy_mev);
            if(resolution_layer_cnn > 0){
                glayer_cnn->SetPoint(glayer_cnn->GetN(), double(e), resolution_layer_cnn);
            }
        }
        
        TH1D *h_layer_parnet = (TH1D*)flayer_parnet->Get(Form("h%i", e));
        if(h_layer_parnet && h_layer_parnet->GetEntries() > 10){
            double resolution_layer_parnet = calculateResolution(h_layer_parnet, true_energy_mev);
            if(resolution_layer_parnet > 0){
                glayer_parnet->SetPoint(glayer_parnet->GetN(), double(e), resolution_layer_parnet);
            }
        }
        
        // Hit level models: 使用高斯拟合计算分辨率
        TH1D *h_hit_cnn = (TH1D*)fhit_cnn->Get(Form("h%i", e));
        if(h_hit_cnn && h_hit_cnn->GetEntries() > 10){
            double resolution_hit_cnn = calculateResolution(h_hit_cnn, true_energy_mev);
            if(resolution_hit_cnn > 0){
                ghit_cnn->SetPoint(ghit_cnn->GetN(), double(e), resolution_hit_cnn);
            }
        }
        
        TH1D *h_hit_parnet = (TH1D*)fhit_parnet->Get(Form("h%i", e));
        if(h_hit_parnet && h_hit_parnet->GetEntries() > 10){
            double resolution_hit_parnet = calculateResolution(h_hit_parnet, true_energy_mev);
            if(resolution_hit_parnet > 0){
                ghit_parnet->SetPoint(ghit_parnet->GetN(), double(e), resolution_hit_parnet);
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
    
    // Layer level models - solid lines
    glayer_mlp->SetLineColor(kBlue);
    glayer_mlp->SetMarkerColor(kBlue);
    glayer_mlp->SetMarkerStyle(21);
    glayer_mlp->SetLineWidth(2);

    glayer_cnn->SetLineColor(kRed);
    glayer_cnn->SetMarkerColor(kRed);
    glayer_cnn->SetMarkerStyle(22);
    glayer_cnn->SetLineWidth(2);

    glayer_parnet->SetLineColor(kMagenta);
    glayer_parnet->SetMarkerColor(kMagenta);
    glayer_parnet->SetMarkerStyle(24);
    glayer_parnet->SetLineWidth(2);
    
    // Hit level models - dashed lines
    ghit_cnn->SetLineColor(kRed);
    ghit_cnn->SetMarkerColor(kRed);
    ghit_cnn->SetMarkerStyle(26);  // Different marker style
    ghit_cnn->SetLineWidth(2);
    ghit_cnn->SetLineStyle(2);  // Dashed line

    ghit_parnet->SetLineColor(kMagenta);
    ghit_parnet->SetMarkerColor(kMagenta);
    ghit_parnet->SetMarkerStyle(25);  // Different marker style
    ghit_parnet->SetLineWidth(2);
    ghit_parnet->SetLineStyle(2);  // Dashed line
    
    // Draw in upper pad - 使用第一个有数据的图来设置坐标轴
    TGraph *first_graph = nullptr;
    if(gmc->GetN() > 0) first_graph = gmc;
    else if(glayer_mlp->GetN() > 0) first_graph = glayer_mlp;
    else if(glayer_cnn->GetN() > 0) first_graph = glayer_cnn;
    else if(glayer_parnet->GetN() > 0) first_graph = glayer_parnet;
    else if(ghit_cnn->GetN() > 0) first_graph = ghit_cnn;
    else if(ghit_parnet->GetN() > 0) first_graph = ghit_parnet;
    
    if(first_graph){
        first_graph->GetXaxis()->SetLabelSize(0);
        first_graph->GetXaxis()->SetTitleSize(0);
        first_graph->GetYaxis()->SetTitle("Resolution");
        first_graph->GetYaxis()->SetRangeUser(0.01,0.28);
        first_graph->GetXaxis()->SetRangeUser(0.,130.);
        first_graph->Draw("APL");
        
        // 绘制其他曲线
        if(gmc->GetN() > 0 && first_graph != gmc) gmc->Draw("PL SAME");
        if(glayer_mlp->GetN() > 0 && first_graph != glayer_mlp) glayer_mlp->Draw("PL SAME");
        if(glayer_cnn->GetN() > 0 && first_graph != glayer_cnn) glayer_cnn->Draw("PL SAME");
        if(glayer_parnet->GetN() > 0 && first_graph != glayer_parnet) glayer_parnet->Draw("PL SAME");
        if(ghit_cnn->GetN() > 0 && first_graph != ghit_cnn) ghit_cnn->Draw("PL SAME");
        if(ghit_parnet->GetN() > 0 && first_graph != ghit_parnet) ghit_parnet->Draw("PL SAME");
    } else {
        std::cout << "Error: No data points found in any graph!" << std::endl;
    }
    
    // Create legend
    TLegend *leg1 = new TLegend(0.5, 0.55, 0.9, 0.9);
    leg1->SetBorderSize(0);
    leg1->SetFillStyle(0);
    if(gmc->GetN() > 0) leg1->AddEntry(gmc, "MC", "PL");
    bool has_layer = (glayer_mlp->GetN() > 0 || glayer_cnn->GetN() > 0 || glayer_parnet->GetN() > 0);
    if(has_layer) leg1->AddEntry((TObject*)0, "Layer Level:", "");
    if(glayer_mlp->GetN() > 0) leg1->AddEntry(glayer_mlp, "Layer MLP", "PL");
    if(glayer_cnn->GetN() > 0) leg1->AddEntry(glayer_cnn, "Layer CNN", "PL");
    if(glayer_parnet->GetN() > 0) leg1->AddEntry(glayer_parnet, "Layer ParNet", "PL");
    bool has_hit = (ghit_cnn->GetN() > 0 || ghit_parnet->GetN() > 0);
    if(has_hit) leg1->AddEntry((TObject*)0, "Hit Level:", "");
    if(ghit_cnn->GetN() > 0) leg1->AddEntry(ghit_cnn, "Hit CNN", "PL");
    if(ghit_parnet->GetN() > 0) leg1->AddEntry(ghit_parnet, "Hit ParNet", "PL");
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
    TGraph *glayer_mlp_diff = new TGraph();
    glayer_mlp_diff->SetName("glayer_mlp_diff");
    TGraph *glayer_cnn_diff = new TGraph();
    glayer_cnn_diff->SetName("glayer_cnn_diff");
    TGraph *glayer_parnet_diff = new TGraph();
    glayer_parnet_diff->SetName("glayer_parnet_diff");
    TGraph *ghit_cnn_diff = new TGraph();
    ghit_cnn_diff->SetName("ghit_cnn_diff");
    TGraph *ghit_parnet_diff = new TGraph();
    ghit_parnet_diff->SetName("ghit_parnet_diff");
    
    // Calculate (y_model - y_mc) / y_mc for each x point
    // Match x values between graphs
    if(gmc->GetN() > 0){
        for (int i = 0; i < gmc->GetN(); i++) {
            double x, y_mc;
            gmc->GetPoint(i, x, y_mc);
            if(y_mc <= 0) continue;  // 避免除零
            
            // Layer level models - 通过匹配x值查找对应点
            for(int j = 0; j < glayer_mlp->GetN(); j++){
                double x_layer_mlp, y_layer_mlp;
                glayer_mlp->GetPoint(j, x_layer_mlp, y_layer_mlp);
                if(TMath::Abs(x_layer_mlp - x) < 0.1){
                    double diff_layer_mlp = (y_layer_mlp - y_mc) / y_mc;
                    glayer_mlp_diff->SetPoint(glayer_mlp_diff->GetN(), x, diff_layer_mlp);
                    break;
                }
            }
            
            for(int j = 0; j < glayer_cnn->GetN(); j++){
                double x_layer_cnn, y_layer_cnn;
                glayer_cnn->GetPoint(j, x_layer_cnn, y_layer_cnn);
                if(TMath::Abs(x_layer_cnn - x) < 0.1){
                    double diff_layer_cnn = (y_layer_cnn - y_mc) / y_mc;
                    glayer_cnn_diff->SetPoint(glayer_cnn_diff->GetN(), x, diff_layer_cnn);
                    break;
                }
            }
            
            for(int j = 0; j < glayer_parnet->GetN(); j++){
                double x_layer_parnet, y_layer_parnet;
                glayer_parnet->GetPoint(j, x_layer_parnet, y_layer_parnet);
                if(TMath::Abs(x_layer_parnet - x) < 0.1){
                    double diff_layer_parnet = (y_layer_parnet - y_mc) / y_mc;
                    glayer_parnet_diff->SetPoint(glayer_parnet_diff->GetN(), x, diff_layer_parnet);
                    break;
                }
            }
            
            // Hit level models - 通过匹配x值查找对应点
            for(int j = 0; j < ghit_cnn->GetN(); j++){
                double x_hit_cnn, y_hit_cnn;
                ghit_cnn->GetPoint(j, x_hit_cnn, y_hit_cnn);
                if(TMath::Abs(x_hit_cnn - x) < 0.1){
                    double diff_hit_cnn = (y_hit_cnn - y_mc) / y_mc;
                    ghit_cnn_diff->SetPoint(ghit_cnn_diff->GetN(), x, diff_hit_cnn);
                    break;
                }
            }
            
            for(int j = 0; j < ghit_parnet->GetN(); j++){
                double x_hit_parnet, y_hit_parnet;
                ghit_parnet->GetPoint(j, x_hit_parnet, y_hit_parnet);
                if(TMath::Abs(x_hit_parnet - x) < 0.1){
                    double diff_hit_parnet = (y_hit_parnet - y_mc) / y_mc;
                    ghit_parnet_diff->SetPoint(ghit_parnet_diff->GetN(), x, diff_hit_parnet);
                    break;
                }
            }
        }
    }
    
    // Style differences - Layer level
    glayer_mlp_diff->SetLineColor(kBlue);
    glayer_mlp_diff->SetMarkerColor(kBlue);
    glayer_mlp_diff->SetMarkerStyle(21);
    glayer_mlp_diff->SetLineWidth(2);

    glayer_cnn_diff->SetLineColor(kRed);
    glayer_cnn_diff->SetMarkerColor(kRed);
    glayer_cnn_diff->SetMarkerStyle(22);
    glayer_cnn_diff->SetLineWidth(2);

    glayer_parnet_diff->SetLineColor(kMagenta);
    glayer_parnet_diff->SetMarkerColor(kMagenta);
    glayer_parnet_diff->SetMarkerStyle(24);
    glayer_parnet_diff->SetLineWidth(2);
    
    // Style differences - Hit level
    ghit_cnn_diff->SetLineColor(kRed);
    ghit_cnn_diff->SetMarkerColor(kRed);
    ghit_cnn_diff->SetMarkerStyle(26);
    ghit_cnn_diff->SetLineWidth(2);
    ghit_cnn_diff->SetLineStyle(2);  // Dashed line

    ghit_parnet_diff->SetLineColor(kMagenta);
    ghit_parnet_diff->SetMarkerColor(kMagenta);
    ghit_parnet_diff->SetMarkerStyle(25);
    ghit_parnet_diff->SetLineWidth(2);
    ghit_parnet_diff->SetLineStyle(2);  // Dashed line
    
    // Draw differences - 使用第一个有数据的图来设置坐标轴
    TGraph *first_diff_graph = nullptr;
    if(glayer_mlp_diff->GetN() > 0) first_diff_graph = glayer_mlp_diff;
    else if(glayer_cnn_diff->GetN() > 0) first_diff_graph = glayer_cnn_diff;
    else if(glayer_parnet_diff->GetN() > 0) first_diff_graph = glayer_parnet_diff;
    else if(ghit_cnn_diff->GetN() > 0) first_diff_graph = ghit_cnn_diff;
    else if(ghit_parnet_diff->GetN() > 0) first_diff_graph = ghit_parnet_diff;
    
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
        if(glayer_mlp_diff->GetN() > 0 && first_diff_graph != glayer_mlp_diff) glayer_mlp_diff->Draw("PL SAME");
        if(glayer_cnn_diff->GetN() > 0 && first_diff_graph != glayer_cnn_diff) glayer_cnn_diff->Draw("PL SAME");
        if(glayer_parnet_diff->GetN() > 0 && first_diff_graph != glayer_parnet_diff) glayer_parnet_diff->Draw("PL SAME");
        if(ghit_cnn_diff->GetN() > 0 && first_diff_graph != ghit_cnn_diff) ghit_cnn_diff->Draw("PL SAME");
        if(ghit_parnet_diff->GetN() > 0 && first_diff_graph != ghit_parnet_diff) ghit_parnet_diff->Draw("PL SAME");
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
    flayer_mlp->Close();
    flayer_cnn->Close();
    flayer_parnet->Close();
    fhit_cnn->Close();
    fhit_parnet->Close();
}

void draw_energy_mean(){
    // Layer level models
    TFile *f = TFile::Open("mc.root","READ");
    TFile *flayer_mlp = TFile::Open("layer_mlp.root","READ");
    TFile *flayer_cnn = TFile::Open("layer_cnn.root","READ");
    TFile *flayer_parnet = TFile::Open("layer_parnet.root","READ");
    
    // Hit level models
    TFile *fhit_cnn = TFile::Open("hit_cnn.root","READ");
    TFile *fhit_parnet = TFile::Open("hit_parnet.root","READ");
    
    // 能量列表
    std::vector<int> energy_list = {5, 10,20, 30, 40, 50, 60, 70, 80, 100};
    
    // 创建图形来存储均值和能量
    TGraph *gmc_mean = new TGraph();
    gmc_mean->SetName("gmc_mean");
    TGraph *gmc_raw = new TGraph();
    gmc_raw->SetName("gmc_raw");
    
    // Layer level graphs
    TGraph *glayer_mlp_mean = new TGraph();
    glayer_mlp_mean->SetName("glayer_mlp_mean");
    TGraph *glayer_cnn_mean = new TGraph();
    glayer_cnn_mean->SetName("glayer_cnn_mean");
    TGraph *glayer_parnet_mean = new TGraph();
    glayer_parnet_mean->SetName("glayer_parnet_mean");
    
    // Hit level graphs
    TGraph *ghit_cnn_mean = new TGraph();
    ghit_cnn_mean->SetName("ghit_cnn_mean");
    TGraph *ghit_parnet_mean = new TGraph();
    ghit_parnet_mean->SetName("ghit_parnet_mean");
    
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
        
        // 读取Layer level模型直方图
        TH1D *h_layer_mlp = (TH1D*)flayer_mlp->Get(Form("h%i", e));
        if(h_layer_mlp){
            double mean_layer_mlp = fitGaussianAroundPeak(h_layer_mlp, 10) / 1000.0;  // 转换为GeV
            glayer_mlp_mean->SetPoint(glayer_mlp_mean->GetN(), true_energy, mean_layer_mlp);
        }
        
        TH1D *h_layer_cnn = (TH1D*)flayer_cnn->Get(Form("h%i", e));
        if(h_layer_cnn){
            double mean_layer_cnn = fitGaussianAroundPeak(h_layer_cnn, 10) / 1000.0;  // 转换为GeV
            glayer_cnn_mean->SetPoint(glayer_cnn_mean->GetN(), true_energy, mean_layer_cnn);
        }
        
        TH1D *h_layer_parnet = (TH1D*)flayer_parnet->Get(Form("h%i", e));
        if(h_layer_parnet){
            double mean_layer_parnet = fitGaussianAroundPeak(h_layer_parnet, 10) / 1000.0;  // 转换为GeV
            glayer_parnet_mean->SetPoint(glayer_parnet_mean->GetN(), true_energy, mean_layer_parnet);
        }
        
        // 读取Hit level模型直方图
        TH1D *h_hit_cnn = (TH1D*)fhit_cnn->Get(Form("h%i", e));
        if(h_hit_cnn){
            double mean_hit_cnn = fitGaussianAroundPeak(h_hit_cnn, 10) / 1000.0;  // 转换为GeV
            ghit_cnn_mean->SetPoint(ghit_cnn_mean->GetN(), true_energy, mean_hit_cnn);
        }
        
        TH1D *h_hit_parnet = (TH1D*)fhit_parnet->Get(Form("h%i", e));
        if(h_hit_parnet){
            double mean_hit_parnet = fitGaussianAroundPeak(h_hit_parnet, 10) / 1000.0;  // 转换为GeV
            ghit_parnet_mean->SetPoint(ghit_parnet_mean->GetN(), true_energy, mean_hit_parnet);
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
    
    // Layer level models - solid lines
    glayer_mlp_mean->SetLineColor(kBlue);
    glayer_mlp_mean->SetMarkerColor(kBlue);
    glayer_mlp_mean->SetMarkerStyle(21);
    glayer_mlp_mean->SetLineWidth(2);
    
    glayer_cnn_mean->SetLineColor(kRed);
    glayer_cnn_mean->SetMarkerColor(kRed);
    glayer_cnn_mean->SetMarkerStyle(22);
    glayer_cnn_mean->SetLineWidth(2);

    glayer_parnet_mean->SetLineColor(kMagenta);
    glayer_parnet_mean->SetMarkerColor(kMagenta);
    glayer_parnet_mean->SetMarkerStyle(24);
    glayer_parnet_mean->SetLineWidth(2);
    
    // Hit level models - dashed lines
    ghit_cnn_mean->SetLineColor(kRed);
    ghit_cnn_mean->SetMarkerColor(kRed);
    ghit_cnn_mean->SetMarkerStyle(26);
    ghit_cnn_mean->SetLineWidth(2);
    ghit_cnn_mean->SetLineStyle(2);  // Dashed line

    ghit_parnet_mean->SetLineColor(kMagenta);
    ghit_parnet_mean->SetMarkerColor(kMagenta);
    ghit_parnet_mean->SetMarkerStyle(25);
    ghit_parnet_mean->SetLineWidth(2);
    ghit_parnet_mean->SetLineStyle(2);  // Dashed line
    
    // Draw in upper pad - 不画MC曲线
    // 使用第一个非空图形来设置坐标轴
    TGraph *first_graph = nullptr;
    if(glayer_mlp_mean->GetN() > 0) first_graph = glayer_mlp_mean;
    else if(glayer_cnn_mean->GetN() > 0) first_graph = glayer_cnn_mean;
    else if(glayer_parnet_mean->GetN() > 0) first_graph = glayer_parnet_mean;
    else if(ghit_cnn_mean->GetN() > 0) first_graph = ghit_cnn_mean;
    else if(ghit_parnet_mean->GetN() > 0) first_graph = ghit_parnet_mean;
    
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
        if(glayer_mlp_mean->GetN() > 0 && first_graph != glayer_mlp_mean) glayer_mlp_mean->Draw("PL SAME");
        if(glayer_cnn_mean->GetN() > 0 && first_graph != glayer_cnn_mean) glayer_cnn_mean->Draw("PL SAME");
        if(glayer_parnet_mean->GetN() > 0 && first_graph != glayer_parnet_mean) glayer_parnet_mean->Draw("PL SAME");
        if(ghit_cnn_mean->GetN() > 0) ghit_cnn_mean->Draw("PL SAME");
        if(ghit_parnet_mean->GetN() > 0) ghit_parnet_mean->Draw("PL SAME");
    }
    
    // Draw diagonal line (y = x) as reference
    TLine *diagonal = new TLine(0, 0, 130, 130);
    diagonal->SetLineStyle(2);
    diagonal->SetLineColor(kGray);
    diagonal->Draw();
    
    // Create legend - 包含Raw MC
    TLegend *leg1 = new TLegend(0.5, 0.5, 0.9, 0.9);
    leg1->SetBorderSize(0);
    leg1->SetFillStyle(0);
    if(gmc_raw->GetN() > 0) leg1->AddEntry(gmc_raw, "Raw MC", "PL");
    leg1->AddEntry((TObject*)0, "Layer Level:", "");
    if(glayer_mlp_mean->GetN() > 0) leg1->AddEntry(glayer_mlp_mean, "Layer MLP", "PL");
    if(glayer_cnn_mean->GetN() > 0) leg1->AddEntry(glayer_cnn_mean, "Layer CNN", "PL");
    if(glayer_parnet_mean->GetN() > 0) leg1->AddEntry(glayer_parnet_mean, "Layer ParNet", "PL");
    leg1->AddEntry((TObject*)0, "Hit Level:", "");
    if(ghit_cnn_mean->GetN() > 0) leg1->AddEntry(ghit_cnn_mean, "Hit CNN", "PL");
    if(ghit_parnet_mean->GetN() > 0) leg1->AddEntry(ghit_parnet_mean, "Hit ParNet", "PL");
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
    
    // Layer level difference graphs
    TGraph *glayer_mlp_diff = new TGraph();
    glayer_mlp_diff->SetName("glayer_mlp_diff");
    TGraph *glayer_cnn_diff = new TGraph();
    glayer_cnn_diff->SetName("glayer_cnn_diff");
    TGraph *glayer_parnet_diff = new TGraph();
    glayer_parnet_diff->SetName("glayer_parnet_diff");
    
    // Hit level difference graphs
    TGraph *ghit_cnn_diff = new TGraph();
    ghit_cnn_diff->SetName("ghit_cnn_diff");
    TGraph *ghit_parnet_diff = new TGraph();
    ghit_parnet_diff->SetName("ghit_parnet_diff");
    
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
    
    // Layer level相对误差: (predicted - true) / true
    for(int i = 0; i < glayer_mlp_mean->GetN(); i++){
        double x, y;
        glayer_mlp_mean->GetPoint(i, x, y);
        if(x > 0){  // 避免除零
            double diff = (y - x) / x;
            glayer_mlp_diff->SetPoint(glayer_mlp_diff->GetN(), x, diff);
        }
    }
    
    for(int i = 0; i < glayer_cnn_mean->GetN(); i++){
        double x, y;
        glayer_cnn_mean->GetPoint(i, x, y);
        if(x > 0){  // 避免除零
            double diff = (y - x) / x;
            glayer_cnn_diff->SetPoint(glayer_cnn_diff->GetN(), x, diff);
        }
    }
    
    for(int i = 0; i < glayer_parnet_mean->GetN(); i++){
        double x, y;
        glayer_parnet_mean->GetPoint(i, x, y);
        if(x > 0){  // 避免除零
            double diff = (y - x) / x;
            glayer_parnet_diff->SetPoint(glayer_parnet_diff->GetN(), x, diff);
        }
    }
    
    // Hit level相对误差: (predicted - true) / true
    for(int i = 0; i < ghit_cnn_mean->GetN(); i++){
        double x, y;
        ghit_cnn_mean->GetPoint(i, x, y);
        if(x > 0){  // 避免除零
            double diff = (y - x) / x;
            ghit_cnn_diff->SetPoint(ghit_cnn_diff->GetN(), x, diff);
        }
    }
    
    for(int i = 0; i < ghit_parnet_mean->GetN(); i++){
        double x, y;
        ghit_parnet_mean->GetPoint(i, x, y);
        if(x > 0){  // 避免除零
            double diff = (y - x) / x;
            ghit_parnet_diff->SetPoint(ghit_parnet_diff->GetN(), x, diff);
        }
    }
    
    // Style differences
    gmc_raw_diff->SetLineColor(kGray+2);
    gmc_raw_diff->SetMarkerColor(kGray+2);
    gmc_raw_diff->SetMarkerStyle(25);
    gmc_raw_diff->SetLineWidth(2);
    gmc_raw_diff->SetLineStyle(2);  // 虚线
    
    // Layer level differences
    glayer_mlp_diff->SetLineColor(kBlue);
    glayer_mlp_diff->SetMarkerColor(kBlue);
    glayer_mlp_diff->SetMarkerStyle(21);
    glayer_mlp_diff->SetLineWidth(2);
    
    glayer_cnn_diff->SetLineColor(kRed);
    glayer_cnn_diff->SetMarkerColor(kRed);
    glayer_cnn_diff->SetMarkerStyle(22);
    glayer_cnn_diff->SetLineWidth(2);

    glayer_parnet_diff->SetLineColor(kMagenta);
    glayer_parnet_diff->SetMarkerColor(kMagenta);
    glayer_parnet_diff->SetMarkerStyle(24);
    glayer_parnet_diff->SetLineWidth(2);
    
    // Hit level differences
    ghit_cnn_diff->SetLineColor(kRed);
    ghit_cnn_diff->SetMarkerColor(kRed);
    ghit_cnn_diff->SetMarkerStyle(26);
    ghit_cnn_diff->SetLineWidth(2);
    ghit_cnn_diff->SetLineStyle(2);  // Dashed line

    ghit_parnet_diff->SetLineColor(kMagenta);
    ghit_parnet_diff->SetMarkerColor(kMagenta);
    ghit_parnet_diff->SetMarkerStyle(25);
    ghit_parnet_diff->SetLineWidth(2);
    ghit_parnet_diff->SetLineStyle(2);  // Dashed line
    
    // Draw differences
    if(glayer_mlp_diff->GetN() > 0){
        glayer_mlp_diff->GetXaxis()->SetTitle("True Energy [GeV]");
        glayer_mlp_diff->GetYaxis()->SetTitle("Relative Difference");
        glayer_mlp_diff->GetXaxis()->SetTitleSize(0.12);
        glayer_mlp_diff->GetXaxis()->SetLabelSize(0.1);
        glayer_mlp_diff->GetXaxis()->SetRangeUser(0.,130.);
        glayer_mlp_diff->GetYaxis()->SetTitleSize(0.12);
        glayer_mlp_diff->GetYaxis()->SetLabelSize(0.1);
        glayer_mlp_diff->GetYaxis()->SetRangeUser(-0.1,0.05);
        glayer_mlp_diff->Draw("APL");
        if(gmc_raw_diff->GetN() > 0) gmc_raw_diff->Draw("PL SAME");
        glayer_cnn_diff->Draw("PL SAME");
        glayer_parnet_diff->Draw("PL SAME");
        ghit_cnn_diff->Draw("PL SAME");
        ghit_parnet_diff->Draw("PL SAME");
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
    flayer_mlp->Close();
    flayer_cnn->Close();
    flayer_parnet->Close();
    fhit_cnn->Close();
    fhit_parnet->Close();
}

void draw(){
    draw_residual();
    draw_energy_mean();
}