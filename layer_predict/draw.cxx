void draw_residual(){
    TFile *f = TFile::Open("reso_mc.root","READ");
    TFile *fmlp = TFile::Open("reso_mlp.root","READ");
    TFile *fcnn = TFile::Open("reso_cnn.root","READ");
    TFile *fparnet = TFile::Open("reso_parnet.root","READ");
    TFile *fbagging = TFile::Open("reso_bagging.root","READ");
    TFile *fhybrid = TFile::Open("reso_hybrid.root","READ");
    TFile *fcalopart = TFile::Open("reso_calopart.root","READ");
    TGraph *gmc = (TGraph*)f->Get("g_fwhm")->Clone("gmc");
    TGraph *gmlp = (TGraph*)fmlp->Get("g_reso")->Clone("gmlp");
    TGraph *gcnn = (TGraph*)fcnn->Get("g_reso")->Clone("gcnn");
    TGraph *gparnet = (TGraph*)fparnet->Get("g_reso")->Clone("gparnet");
    TGraph *gbagging = (TGraph*)fbagging->Get("g_reso")->Clone("gbagging");
    TGraph *ghybrid = (TGraph*)fhybrid->Get("g_reso")->Clone("ghybrid");
    TGraph *gcalopart = (TGraph*)fcalopart->Get("g_reso")->Clone("gcalopart");
    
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
    gmc->GetYaxis()->SetRangeUser(0.01,0.28);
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

    gbagging->SetLineColor(kGreen+2);
    gbagging->SetMarkerColor(kGreen+2);
    gbagging->SetMarkerStyle(25);
    gbagging->SetLineWidth(2);

    ghybrid->SetLineColor(kOrange+1);
    ghybrid->SetMarkerColor(kOrange+1);
    ghybrid->SetMarkerStyle(23);
    ghybrid->SetLineWidth(2);

    gcalopart->SetLineColor(kCyan+1);
    gcalopart->SetMarkerColor(kCyan+1);
    gcalopart->SetMarkerStyle(26);
    gcalopart->SetLineWidth(2);
    
    // Draw in upper pad
    gmc->GetXaxis()->SetLabelSize(0);
    gmc->GetXaxis()->SetTitleSize(0);
    gmc->GetYaxis()->SetTitle("Resolution");
    gmc->Draw("APL");
    gmlp->Draw("PL SAME");
    gcnn->Draw("PL SAME");
    gparnet->Draw("PL SAME");
    gbagging->Draw("PL SAME");
    ghybrid->Draw("PL SAME");
    gcalopart->Draw("PL SAME");
    
    // Create legend
    TLegend *leg1 = new TLegend(0.6, 0.65, 0.9, 0.9);
    leg1->SetBorderSize(0);
    leg1->SetFillStyle(0);
    leg1->AddEntry(gmc, "MC", "PL");
    leg1->AddEntry(gmlp, "MLP", "PL");
    leg1->AddEntry(gcnn, "CNN", "PL");
    leg1->AddEntry(gparnet, "ParNet", "PL");
    leg1->AddEntry(gbagging, "Bagging", "PL");
    leg1->AddEntry(ghybrid, "Hybrid", "PL");
    leg1->AddEntry(gcalopart, "CaloParT", "PL");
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
    int npoints = gmc->GetN();
    
    // Create graphs for relative differences
    TGraph *gmlp_diff = new TGraph();
    gmlp_diff->SetName("gmlp_diff");
    TGraph *gcnn_diff = new TGraph();
    gcnn_diff->SetName("gcnn_diff");
    TGraph *gparnet_diff = new TGraph();
    gparnet_diff->SetName("gparnet_diff");
    TGraph *gbagging_diff = new TGraph();
    gbagging_diff->SetName("gbagging_diff");
    TGraph *ghybrid_diff = new TGraph();
    ghybrid_diff->SetName("ghybrid_diff");
    TGraph *gcalopart_diff = new TGraph();
    gcalopart_diff->SetName("gcalopart_diff");
    // Calculate (y_mlp - y_mc) / y_mc for each x point
    // Match x values between graphs
    for (int i = 0; i < npoints; i++) {
        double x, y_mlp,y_mc,y_cnn,y_parnet,y_bagging,y_hybrid,y_calopart;
        gmlp->GetPoint(i, x, y_mlp);
        gmc->GetPoint(i, x, y_mc);
        gcnn->GetPoint(i, x, y_cnn);
        gparnet->GetPoint(i,x,y_parnet);
        gbagging->GetPoint(i,x,y_bagging);
        ghybrid->GetPoint(i,x,y_hybrid);
        gcalopart->GetPoint(i,x,y_calopart);
        double diff_mlp = (y_mlp - y_mc) / y_mc;
        gmlp_diff->SetPoint(gmlp_diff->GetN(), x, diff_mlp);
        double diff_cnn = (y_cnn - y_mc) / y_mc;
        gcnn_diff->SetPoint(gcnn_diff->GetN(), x, diff_cnn);
        double diff_parnet = (y_parnet - y_mc) / y_mc;
        gparnet_diff->SetPoint(gparnet_diff->GetN(), x, diff_parnet);
        double diff_bagging = (y_bagging - y_mc) / y_mc;
        gbagging_diff->SetPoint(gbagging_diff->GetN(), x, diff_bagging);
        double diff_hybrid = (y_hybrid - y_mc) / y_mc;
        ghybrid_diff->SetPoint(ghybrid_diff->GetN(), x, diff_hybrid);
        double diff_calopart = (y_calopart - y_mc) / y_mc;
        gcalopart_diff->SetPoint(gcalopart_diff->GetN(), x, diff_calopart);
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

    gbagging_diff->SetLineColor(kGreen+2);
    gbagging_diff->SetMarkerColor(kGreen+2);
    gbagging_diff->SetMarkerStyle(25);
    gbagging_diff->SetLineWidth(2);

    ghybrid_diff->SetLineColor(kOrange+1);
    ghybrid_diff->SetMarkerColor(kOrange+1);
    ghybrid_diff->SetMarkerStyle(23);
    ghybrid_diff->SetLineWidth(2);

    gcalopart_diff->SetLineColor(kCyan+1);
    gcalopart_diff->SetMarkerColor(kCyan+1);
    gcalopart_diff->SetMarkerStyle(26);
    gcalopart_diff->SetLineWidth(2);
    
    // Draw differences
    gmlp_diff->GetXaxis()->SetTitle("Incident Energy [GeV]");
    gmlp_diff->GetYaxis()->SetTitle("Relative Difference");
    gmlp_diff->GetXaxis()->SetTitleSize(0.12);
    // gmlp_diff->GetXaxis()->SetTitleOffset(1.0);
    gmlp_diff->GetXaxis()->SetLabelSize(0.1);
    gmlp_diff->GetXaxis()->SetRangeUser(0.,130.);
    gmlp_diff->GetYaxis()->SetTitleSize(0.12);
    // gmlp_diff->GetYaxis()->SetTitleOffset(0.5);
    gmlp_diff->GetYaxis()->SetLabelSize(0.1);
    gmlp_diff->GetYaxis()->SetRangeUser(-0.5,0.1);
    gmlp_diff->Draw("APL");
    gcnn_diff->Draw("PL SAME");
    gparnet_diff->Draw("PL SAME");
    gbagging_diff->Draw("PL SAME");
    ghybrid_diff->Draw("PL SAME");
    gcalopart_diff->Draw("PL SAME");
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
    fbagging->Close();
    fhybrid->Close();
    fcalopart->Close();
}

void draw_energy_mean(){
    TFile *f = TFile::Open("reso_mc.root","READ");
    TFile *fmlp = TFile::Open("reso_mlp.root","READ");
    TFile *fcnn = TFile::Open("reso_cnn.root","READ");
    TFile *fparnet = TFile::Open("reso_parnet.root","READ");
    TFile *fbagging = TFile::Open("reso_bagging.root","READ");
    TFile *fhybrid = TFile::Open("reso_hybrid.root","READ");
    TFile *fcalopart = TFile::Open("reso_calopart.root","READ");
    
    // 能量列表
    std::vector<int> energy_list = {5, 10, 20, 30, 40, 50, 60, 70, 80, 100};
    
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
    TGraph *gbagging_mean = new TGraph();
    gbagging_mean->SetName("gbagging_mean");
    TGraph *ghybrid_mean = new TGraph();
    ghybrid_mean->SetName("ghybrid_mean");
    TGraph *gcalopart_mean = new TGraph();
    gcalopart_mean->SetName("gcalopart_mean");
    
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
        // 获取最大值处的x值 [MeV]，需要转换为GeV
        int max_bin_mc = h_mc->GetMaximumBin();
        double mean_mc = h_mc->GetXaxis()->GetBinCenter(max_bin_mc) / 1000.0;  // 转换为GeV
        gmc_mean->SetPoint(gmc_mean->GetN(), true_energy, mean_mc);
        
        // Raw MC: 使用 * 62.5 的方式（bin宽度）
        double mean_mc_raw = h_mc->GetXaxis()->GetBinCenter(max_bin_mc) * 64. / 1000.0;  // 转换为GeV
        gmc_raw->SetPoint(gmc_raw->GetN(), true_energy, mean_mc_raw);
        
        // 读取MLP直方图
        TH1D *h_mlp = (TH1D*)fmlp->Get(Form("h%i", e));
        if(h_mlp){
            int max_bin_mlp = h_mlp->GetMaximumBin();
            double mean_mlp = h_mlp->GetXaxis()->GetBinCenter(max_bin_mlp) / 1000.0;  // 转换为GeV
            gmlp_mean->SetPoint(gmlp_mean->GetN(), true_energy, mean_mlp);
        }
        
        // 读取CNN直方图
        TH1D *h_cnn = (TH1D*)fcnn->Get(Form("h%i", e));
        if(h_cnn){
            int max_bin_cnn = h_cnn->GetMaximumBin();
            double mean_cnn = h_cnn->GetXaxis()->GetBinCenter(max_bin_cnn) / 1000.0;  // 转换为GeV
            gcnn_mean->SetPoint(gcnn_mean->GetN(), true_energy, mean_cnn);
        }
        
        // 读取ParNet直方图
        TH1D *h_parnet = (TH1D*)fparnet->Get(Form("h%i", e));
        if(h_parnet){
            int max_bin_parnet = h_parnet->GetMaximumBin();
            double mean_parnet = h_parnet->GetXaxis()->GetBinCenter(max_bin_parnet) / 1000.0;  // 转换为GeV
            gparnet_mean->SetPoint(gparnet_mean->GetN(), true_energy, mean_parnet);
        }
        
        // 读取Bagging直方图
        TH1D *h_bagging = (TH1D*)fbagging->Get(Form("h%i", e));
        if(h_bagging){
            int max_bin_bagging = h_bagging->GetMaximumBin();
            double mean_bagging = h_bagging->GetXaxis()->GetBinCenter(max_bin_bagging) / 1000.0;  // 转换为GeV
            gbagging_mean->SetPoint(gbagging_mean->GetN(), true_energy, mean_bagging);
        }
        
        // 读取Hybrid直方图
        TH1D *h_hybrid = (TH1D*)fhybrid->Get(Form("h%i", e));
        if(h_hybrid){
            int max_bin_hybrid = h_hybrid->GetMaximumBin();
            double mean_hybrid = h_hybrid->GetXaxis()->GetBinCenter(max_bin_hybrid) / 1000.0;  // 转换为GeV
            ghybrid_mean->SetPoint(ghybrid_mean->GetN(), true_energy, mean_hybrid);
        }
        
        // 读取CaloParT直方图
        TH1D *h_calopart = (TH1D*)fcalopart->Get(Form("h%i", e));
        if(h_calopart){
            int max_bin_calopart = h_calopart->GetMaximumBin();
            double mean_calopart = h_calopart->GetXaxis()->GetBinCenter(max_bin_calopart) / 1000.0;  // 转换为GeV
            gcalopart_mean->SetPoint(gcalopart_mean->GetN(), true_energy, mean_calopart);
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

    gbagging_mean->SetLineColor(kGreen+2);
    gbagging_mean->SetMarkerColor(kGreen+2);
    gbagging_mean->SetMarkerStyle(25);
    gbagging_mean->SetLineWidth(2);

    ghybrid_mean->SetLineColor(kOrange+1);
    ghybrid_mean->SetMarkerColor(kOrange+1);
    ghybrid_mean->SetMarkerStyle(23);
    ghybrid_mean->SetLineWidth(2);

    gcalopart_mean->SetLineColor(kCyan+1);
    gcalopart_mean->SetMarkerColor(kCyan+1);
    gcalopart_mean->SetMarkerStyle(26);
    gcalopart_mean->SetLineWidth(2);
    
    // Draw in upper pad - 不画MC曲线
    // 使用第一个非空图形来设置坐标轴
    TGraph *first_graph = nullptr;
    if(gmlp_mean->GetN() > 0) first_graph = gmlp_mean;
    else if(gcnn_mean->GetN() > 0) first_graph = gcnn_mean;
    else if(gparnet_mean->GetN() > 0) first_graph = gparnet_mean;
    else if(gbagging_mean->GetN() > 0) first_graph = gbagging_mean;
    else if(ghybrid_mean->GetN() > 0) first_graph = ghybrid_mean;
    else if(gcalopart_mean->GetN() > 0) first_graph = gcalopart_mean;
    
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
        if(gbagging_mean->GetN() > 0 && first_graph != gbagging_mean) gbagging_mean->Draw("PL SAME");
        if(ghybrid_mean->GetN() > 0 && first_graph != ghybrid_mean) ghybrid_mean->Draw("PL SAME");
        if(gcalopart_mean->GetN() > 0 && first_graph != gcalopart_mean) gcalopart_mean->Draw("PL SAME");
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
    if(gbagging_mean->GetN() > 0) leg1->AddEntry(gbagging_mean, "Bagging", "PL");
    if(ghybrid_mean->GetN() > 0) leg1->AddEntry(ghybrid_mean, "Hybrid", "PL");
    if(gcalopart_mean->GetN() > 0) leg1->AddEntry(gcalopart_mean, "CaloParT", "PL");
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
    TGraph *gbagging_diff = new TGraph();
    gbagging_diff->SetName("gbagging_diff");
    TGraph *ghybrid_diff = new TGraph();
    ghybrid_diff->SetName("ghybrid_diff");
    TGraph *gcalopart_diff = new TGraph();
    gcalopart_diff->SetName("gcalopart_diff");
    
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
        
        // MLP相对误差: (peak_mlp - true_energy) / true_energy
        for(int j = 0; j < gmlp_mean->GetN(); j++){
            double x_mlp, y_mlp;
            gmlp_mean->GetPoint(j, x_mlp, y_mlp);
            if(TMath::Abs(x_mlp - true_energy) < 0.1){  // 匹配能量点
                double diff_mlp = (y_mlp - true_energy) / true_energy;
                gmlp_diff->SetPoint(gmlp_diff->GetN(), true_energy, diff_mlp);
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
        
        // Bagging相对误差: (peak_bagging - true_energy) / true_energy
        for(int j = 0; j < gbagging_mean->GetN(); j++){
            double x_bagging, y_bagging;
            gbagging_mean->GetPoint(j, x_bagging, y_bagging);
            if(TMath::Abs(x_bagging - true_energy) < 0.1){
                double diff_bagging = (y_bagging - true_energy) / true_energy;
                gbagging_diff->SetPoint(gbagging_diff->GetN(), true_energy, diff_bagging);
                break;
            }
        }
        
        // Hybrid相对误差: (peak_hybrid - true_energy) / true_energy
        for(int j = 0; j < ghybrid_mean->GetN(); j++){
            double x_hybrid, y_hybrid;
            ghybrid_mean->GetPoint(j, x_hybrid, y_hybrid);
            if(TMath::Abs(x_hybrid - true_energy) < 0.1){
                double diff_hybrid = (y_hybrid - true_energy) / true_energy;
                ghybrid_diff->SetPoint(ghybrid_diff->GetN(), true_energy, diff_hybrid);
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

    gbagging_diff->SetLineColor(kGreen+2);
    gbagging_diff->SetMarkerColor(kGreen+2);
    gbagging_diff->SetMarkerStyle(25);
    gbagging_diff->SetLineWidth(2);

    ghybrid_diff->SetLineColor(kOrange+1);
    ghybrid_diff->SetMarkerColor(kOrange+1);
    ghybrid_diff->SetMarkerStyle(23);
    ghybrid_diff->SetLineWidth(2);

    gcalopart_diff->SetLineColor(kCyan+1);
    gcalopart_diff->SetMarkerColor(kCyan+1);
    gcalopart_diff->SetMarkerStyle(26);
    gcalopart_diff->SetLineWidth(2);
    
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
        gbagging_diff->Draw("PL SAME");
        ghybrid_diff->Draw("PL SAME");
        gcalopart_diff->Draw("PL SAME");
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
    fbagging->Close();
    fhybrid->Close();
    fcalopart->Close();
}

void draw(){
    draw_residual();
    draw_energy_mean();
}