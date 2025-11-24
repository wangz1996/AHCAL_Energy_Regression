void hitn(){
    ROOT::RDataFrame df("EventTree", "/home/wangzhen/CEPC/AHCAL/MC.root");
    TH1D *h = new TH1D("h", "h", 100, 0, 800);
    df.Foreach([h](const std::vector<double>& e){
        int n=0;
        for(auto x : e){
            if(x > 0.5){
                n++;
            }
        }
        h->Fill(n);
    }, {"Hit_Energy"});
    TFile *f = new TFile("hitn.root", "RECREATE");
    h->Write();
    f->Close();
}