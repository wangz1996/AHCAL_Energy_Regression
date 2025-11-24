void bagging(const int& e){
	//File and tree of MLP
	TFile *fmlp=TFile::Open(Form("/home/wangzhen/CEPC/AHCAL/energy/MLP/predict/MC_pi_%i_mlp_prediction.root",e),"READ");
	TTree *tmlp = (TTree*)fmlp->Get("EventTree");
	//File of CNN
	TFile *fcnn=TFile::Open(Form("/home/wangzhen/CEPC/AHCAL/energy/1DCNN/predict/MC_pi_%i_1dcnn_prediction.root",e),"READ");
	TTree *tcnn = (TTree*)fcnn->Get("EventTree");
	//File of Parnet
	TFile *fpnet=TFile::Open(Form("/home/wangzhen/CEPC/AHCAL/energy/ParNet/predict/MC_pi_%i_parnet_prediction.root",e),"READ");
	TTree *tpnet = (TTree*)fpnet->Get("EventTree");

	double score_mlp,score_cnn,score_pnet;
	tmlp->SetBranchAddress("PredictedEnergy",&score_mlp);
	tcnn->SetBranchAddress("PredictedEnergy",&score_cnn);
	tpnet->SetBranchAddress("PredictedEnergy",&score_pnet);

	TFile *fout=new TFile(Form("bagging_%i.root",e),"RECREATE");
	TTree *tout=tmlp->CloneTree(0);
	float score_bagging;
	tout->Branch("score_bagging",&score_bagging);
	for(int i=0;i<tmlp->GetEntries();i++){
		tmlp->GetEntry(i);
		tcnn->GetEntry(i);
		tpnet->GetEntry(i);
		//std::cout<<score_mlp<<" "<<score_cnn<<" "<<score_pnet<<std::endl;
		score_bagging = (score_mlp+score_cnn+score_pnet)/3.;
		tout->Fill();
	}
	fout->cd();
	tout->Write();
	fout->Close();

}
