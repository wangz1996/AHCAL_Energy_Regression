void draw_mc(){
    std::vector<float> e,reso,reso_fwhm;
    TFile *fout=new TFile("reso_mc.root","RECREATE");
    std::vector<TH1D*> hs;
    std::vector<int> energy_list = {5,10, 20, 30, 40, 50, 60, 70, 80, 100};
    for(int i : energy_list){
        if(i==90 || i==110 )continue;
        ROOT::RDataFrame df("EventTree", Form("/mnt/AHCAL/test/MC/MC_pi_%i.root",i));
    TH1D *h=new TH1D(Form("h%i",i),Form("KE %i",i),100,0.,float(i)*1.6*15.);
    df.Foreach([h](const double& e){h->Fill(e);},{"Energy_HCAL"});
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
    
    double fwhm = right_edge - left_edge;
    
    // 使用FWHM/2.35估算RMS
    double rms = fwhm / 2.35;
    
    // 使用Crystal Ball函数拟合
    TF1 *crystalball = new TF1("crystalball", 
        "[0]*exp(-0.5*((x-[1])/[2])^2) * (1 + [3]*((x-[1])/[2]) + [4]*((x-[1])/[2])^2)", 
        left_edge, right_edge);
    
    // Crystal Ball函数参数: [0]=Amplitude, [1]=Mean, [2]=Sigma, [3]=Alpha, [4]=N
    crystalball->SetParameters(max_value, mean, rms, 0.1, 0.1);
    crystalball->SetParNames("Amplitude", "Mean", "Sigma", "Alpha", "N");
    
    // 设置参数范围
    crystalball->SetParLimits(0, 0, max_value * 2);        // 幅度
    crystalball->SetParLimits(1, mean * 0.8, mean * 1.2);  // 均值
    crystalball->SetParLimits(2, rms * 0.5, rms * 2.0);   // 标准差
    crystalball->SetParLimits(3, -1.0, 1.0);              // Alpha (非对称参数)
    crystalball->SetParLimits(4, 0.0, 2.0);               // N (尾部参数)
    
    // 仅使用FWHM范围内的数据进行拟合
    // 可选：使用更严格的FWHM范围（例如0.8*FWHM）
    double strict_left = mean - 1 * fwhm;   // 使用0.8*FWHM范围
    double strict_right = mean + 1 * fwhm;
    
    // 确保范围在直方图范围内
    if (strict_left < h->GetBinLowEdge(1)) strict_left = h->GetBinLowEdge(1);
    if (strict_right > h->GetBinLowEdge(h->GetNbinsX() + 1)) strict_right = h->GetBinLowEdge(h->GetNbinsX() + 1);
    
    h->Fit(crystalball, "R", "", strict_left, strict_right);
    
    // 打印参数
    std::cout<< "=== MC Original Energy_HCAL - KE " << i << " GeV ===" << std::endl;
    std::cout<< "Peak position (bin center): " << mean << std::endl;
    std::cout<< "Full FWHM range: [" << left_edge << ", " << right_edge << "]" << std::endl;
    std::cout<< "Fitting range: [" << strict_left << ", " << strict_right << "]" << std::endl;
    std::cout<< "FWHM: " << fwhm << std::endl;
    std::cout<< "FWHM/2.35 (estimated RMS): " << fwhm/2.35 << std::endl;
    std::cout<< "Crystal Ball Fit Parameters:" << std::endl;
    std::cout<< "  Amplitude: " << crystalball->GetParameter(0) << std::endl;
    std::cout<< "  Mean: " << crystalball->GetParameter(1) << std::endl;
    std::cout<< "  Sigma: " << crystalball->GetParameter(2) << std::endl;
    std::cout<< "  Alpha: " << crystalball->GetParameter(3) << std::endl;
    std::cout<< "  N: " << crystalball->GetParameter(4) << std::endl;
    std::cout<< "Resolution (Sigma/Mean): " << crystalball->GetParameter(2)/crystalball->GetParameter(1) << std::endl;
    std::cout<< "Chi2/NDF: " << crystalball->GetChisquare()/crystalball->GetNDF() << std::endl;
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
        reso.push_back(crystalball->GetParameter(2)/float(i)/1000.);
        reso_fwhm.push_back(fwhm/2.35/mean);
    }
    TGraph *g = new TGraph(e.size(), &e[0], &reso[0]);
    TGraph *g_fwhm = new TGraph(e.size(), &e[0], &reso_fwhm[0]);
    g_fwhm->SetName("g_fwhm");
    g_fwhm->SetTitle("MC Original Energy_HCAL Resolution vs KE");
    g_fwhm->GetXaxis()->SetTitle("KE [GeV]");
    g_fwhm->GetYaxis()->SetTitle("Resolution");
    g->SetName("g_mc");
    g->SetTitle("MC Original Energy_HCAL Resolution vs KE");
    g->GetXaxis()->SetTitle("KE [GeV]");
    g->GetYaxis()->SetTitle("Resolution (FWHM/2.35)");
    fout->cd();
    std::vector<float> e2,reso2; // Yukun data
    e2=std::vector<float>{10.13,20.,30.,40.,50.09,59.95,70.,80.,100.,120.};
    reso2=std::vector<float>{0.1607,0.1354,0.1097,0.0958,0.0860,0.0771,0.0706,0.0652,0.06,0.055};
    TGraph *g2 = new TGraph(e2.size(), &e2[0], &reso2[0]);
    g2->SetName("g_60");
    g2->SetTitle("Reso vs KE");
    g2->GetXaxis()->SetTitle("KE [GeV]");
    g2->GetYaxis()->SetTitle("Reso");
    for(int i=0;i<hs.size();i++){
        hs[i]->Write();
    }
    g->Write();
    g_fwhm->Write();
    g2->Write();
    fout->Close();
}

void draw_data(){
    std::vector<float> e,reso,reso_fwhm;
    TFile *fout=new TFile("reso_data.root","RECREATE");
    std::vector<TH1D*> hs;
    for(int i=10;i<=120;i+=10){
        if(i==90 || i==110 )continue;
        ROOT::RDataFrame df("EventTree", Form("/home/wangzhen/CEPC/AHCAL/sample/test/Data/Data_%i.root",i));
    TH1D *h=new TH1D(Form("h%i",i),Form("KE %i",i),1000,0.,2500.);
    df.Foreach([h](const double& e){if(e>60.)h->Fill(e);},{"Energy_HCAL"});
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
    
    double fwhm = right_edge - left_edge;
    
    // 使用FWHM/2.35估算RMS
    double rms = fwhm / 2.35;
    
    // 使用Crystal Ball函数拟合
    TF1 *crystalball = new TF1("crystalball", 
        "[0]*exp(-0.5*((x-[1])/[2])^2) * (1 + [3]*((x-[1])/[2]) + [4]*((x-[1])/[2])^2)", 
        left_edge, right_edge);
    
    // Crystal Ball函数参数: [0]=Amplitude, [1]=Mean, [2]=Sigma, [3]=Alpha, [4]=N
    crystalball->SetParameters(max_value, mean, rms, 0.1, 0.1);
    crystalball->SetParNames("Amplitude", "Mean", "Sigma", "Alpha", "N");
    
    // 设置参数范围
    crystalball->SetParLimits(0, 0, max_value * 2);        // 幅度
    crystalball->SetParLimits(1, mean * 0.8, mean * 1.2);  // 均值
    crystalball->SetParLimits(2, rms * 0.5, rms * 2.0);   // 标准差
    crystalball->SetParLimits(3, -1.0, 1.0);              // Alpha (非对称参数)
    crystalball->SetParLimits(4, 0.0, 2.0);               // N (尾部参数)
    
    // 仅使用FWHM范围内的数据进行拟合
    // 可选：使用更严格的FWHM范围（例如0.8*FWHM）
    double strict_left = 0.;   // 使用0.8*FWHM范围
    double strict_right = mean + 5 * fwhm;
    
    // 确保范围在直方图范围内
    if (strict_left < h->GetBinLowEdge(1)) strict_left = h->GetBinLowEdge(1);
    if (strict_right > h->GetBinLowEdge(h->GetNbinsX() + 1)) strict_right = h->GetBinLowEdge(h->GetNbinsX() + 1);
    
    h->Fit(crystalball, "R", "", strict_left, strict_right);
    
    // 打印参数
    std::cout<< "=== MC Original Energy_HCAL - KE " << i << " GeV ===" << std::endl;
    std::cout<< "Peak position (bin center): " << mean << std::endl;
    std::cout<< "Full FWHM range: [" << left_edge << ", " << right_edge << "]" << std::endl;
    std::cout<< "Fitting range: [" << strict_left << ", " << strict_right << "]" << std::endl;
    std::cout<< "FWHM: " << fwhm << std::endl;
    std::cout<< "FWHM/2.35 (estimated RMS): " << fwhm/2.35 << std::endl;
    std::cout<< "Crystal Ball Fit Parameters:" << std::endl;
    std::cout<< "  Amplitude: " << crystalball->GetParameter(0) << std::endl;
    std::cout<< "  Mean: " << crystalball->GetParameter(1) << std::endl;
    std::cout<< "  Sigma: " << crystalball->GetParameter(2) << std::endl;
    std::cout<< "  Alpha: " << crystalball->GetParameter(3) << std::endl;
    std::cout<< "  N: " << crystalball->GetParameter(4) << std::endl;
    std::cout<< "Resolution (Sigma/Mean): " << crystalball->GetParameter(2)/crystalball->GetParameter(1) << std::endl;
    std::cout<< "Chi2/NDF: " << crystalball->GetChisquare()/crystalball->GetNDF() << std::endl;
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
        reso.push_back(crystalball->GetParameter(2)/crystalball->GetParameter(1));
        reso_fwhm.push_back(fwhm/2.35/mean);
    }
    TGraph *g = new TGraph(e.size(), &e[0], &reso[0]);
    TGraph *g_fwhm = new TGraph(e.size(), &e[0], &reso_fwhm[0]);
    g_fwhm->SetName("g_data_fwhm");
    g_fwhm->SetTitle("MC Original Energy_HCAL Resolution vs KE");
    g_fwhm->GetXaxis()->SetTitle("KE [GeV]");
    g_fwhm->GetYaxis()->SetTitle("Resolution");
    g->SetName("g_data");
    g->SetTitle("Data Original Energy_HCAL Resolution vs KE");
    g->GetXaxis()->SetTitle("KE [GeV]");
    g->GetYaxis()->SetTitle("Resolution (FWHM/2.35)");
    fout->cd();
    std::vector<float> e2,reso2; // Yukun data
    e2=std::vector<float>{10.13,20.,30.,40.,50.09,59.95,70.,80.,100.,120.};
    reso2=std::vector<float>{0.1607,0.1354,0.1097,0.0958,0.0860,0.0771,0.0706,0.0652,0.06,0.055};
    TGraph *g2 = new TGraph(e2.size(), &e2[0], &reso2[0]);
    g2->SetName("g_60");
    g2->SetTitle("Reso vs KE");
    g2->GetXaxis()->SetTitle("KE [GeV]");
    g2->GetYaxis()->SetTitle("Reso");
    for(int i=0;i<hs.size();i++){
        hs[i]->Write();
    }
    g->Write();
    g_fwhm->Write();
    g2->Write();
    fout->Close();
}
