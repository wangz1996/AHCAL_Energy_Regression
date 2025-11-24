# An example python script for making a tidy plot with several lines on it
# I'm using TProfiles because that's what is in the TIDA output, but 
# the standard histogram is a "TH1F" and the exact same commands work for it.
# If you want to use graphs instead of histograms you can check out
# the other example script in here.

import ROOT
import math

# Imports ATLAS style for plotting
# You have to have set it up first (see README for instructions)
# You can run it without this but it will have an ugly stats box and so on
# that you'd have to turn off manually.
import VPStyle
ROOT.SetVPStyle()
ROOT.gROOT.SetBatch(True)

# Load some histos from the example file
# (Gaussian limits from 2016 TLA conf)
fcnn = ROOT.TFile.Open("../reso_cnn.root","READ")
fpart = ROOT.TFile.Open("../reso_calopart.root","READ")
fmc = ROOT.TFile.Open("../reso_mc.root","READ")
fmlp = ROOT.TFile.Open("../reso_mlp.root","READ")
fparnet = ROOT.TFile.Open("../reso_parnet.root","READ")
# fdata = ROOT.TFile.Open("reso_data.root","READ")


mini=9999.
maxi=0.

# gmlp = fmlp.Get("h20")
# gmlp.Scale(1./gmlp.Integral())
# histos.append(gmlp)
# legendLines.append("MLP 20GeV")

def plot_mc(e):
  histos = []
  legendLines = []
  gmc = fmc.Get(f"h{int(e)}")
  gmc.Scale(1./gmc.Integral())
  histos.append(gmc)
  legendLines.append(f"MC {e}GeV")
  # Make a canvas to put the plot on.
  # We don't want log axes for this plot, 
  # but if you do you can control them here.
  c = ROOT.TCanvas("canvas",'',0,0,1024,768)
  c.SetLogx(False)
  c.SetLogy(False)
  c.SetGridx(0)
  c.SetGridy(0)

  # Decide what x and y range to use in the display.
  xRange = [-3.2,3.2]
  yRange = [0.9,1.1]

  # Decide what colours to use.
  # These ones look decent, but obviously use
  # whatever you like best.
  goodColours = [ROOT.kCyan+2,ROOT.kBlue+1,ROOT.kMagenta+1,ROOT.kOrange,ROOT.kBlack]

  # Make a legend.
  # These are the locations of the left side, bottom side, right
  # side, and top, as fractions of the canvas.
  legend = ROOT.TLegend(0.2,0.72,0.42,0.92)
  # Make the text a nice fond, and big enough
  legend.SetTextFont(42)
  legend.SetTextSize(0.04)
  # A few more formatting things .....
  legend.SetBorderSize(0)
  legend.SetLineColor(0)
  legend.SetLineStyle(1)
  legend.SetLineWidth(3)
  legend.SetFillColor(0)
  legend.SetFillStyle(0)

  # Draw each histogram.
  # You really shouldn't put two histograms with different
  # x axes on the same plot - I'm only doing it here
  # to show you how to draw multiple plots on the same
  # canvas.
  for histo, line in zip(histos,legendLines) :

    index = histos.index(histo)
    colour = goodColours[index]

    # Set up marker to look nice
    histo.SetMarkerColor(colour)
    histo.SetMarkerSize(1)  
    histo.SetMarkerStyle(20+index)

    # Set up line to look nice
    histo.SetLineColor(colour)
    histo.SetLineWidth(3)
    # 如果是g_60线，设置为虚线
    if "0%" in line:
      histo.SetLineStyle(2)  # 虚线
    else:
      histo.SetLineStyle(1)  # 实线

    # Make sure we don't get a fill
    histo.SetFillColor(0)
    histo.GetXaxis().SetNdivisions(505)

    # Label my axes!!
    histo.GetXaxis().SetTitle("Sum of hits Energy[MeV]")
    histo.GetYaxis().SetTitle("Events/bin")
    # Move the label around if you want
    histo.GetYaxis().SetTitleOffset(1.5)

    # Set the limit for the axes
    histo.GetYaxis().SetRangeUser(0.001,histo.GetMaximum()*1.2)
    # histo.GetXaxis().SetRangeUser(0.,histo.GetBinCenter(histo.GetMaximumBin())*1.6)

    if index==0 :
      histo.Draw("H") # Draw data points (you'll get error bars by default)
    else :
      histo.Draw("H SAME") # SAME means don't get rid of the previous stuff on the canvas

    # Fill entry into legend
    # "PL" means both the line and point style
    # will show up in the legend.
    legend.AddEntry(histo,line,"PL")

  # Actually draw the legend
  legend.Draw()

  # This is one way to draw text on the plot
  myLatex = ROOT.TLatex()
  myLatex.SetTextColor(ROOT.kBlack)
  myLatex.SetNDC()

  # Put an VLAST-P Internal label
  # I think it has to be Helvetica
  myLatex.SetTextSize(0.05)
  myLatex.SetTextFont(72)
  # These are the x and y coordinates of the bottom left corner of the text
  # as fractions of the canvas
  myLatex.DrawLatex(0.18,0.18,"CEPC")
  # Now we switch back to normal font for the "Internal"
  myLatex.SetTextFont(42)
  myLatex.DrawLatex(0.35,0.18,"AHCAL")

  # Update the canvas
  c.Update()

  # Save the output as a .eps, a .C, and a .root
  c.SaveAs(f"MC_{int(e)}GeV.png")


def plot_e(e,xmin,xmax):
  histos = []
  legendLines = []
  # gmlp = fmlp.Get(f"h{int(e)}")
  # gmlp.Scale(1./gmlp.Integral())
  # histos.append(gmlp)
  # legendLines.append(f"MLP {e}GeV")
  
  gcnn = fcnn.Get(f"h{int(e)}")
  gcnn.Scale(1./gcnn.Integral())
  histos.append(gcnn)
  legendLines.append(f"CNN {e}GeV")

  gparnet = fparnet.Get(f"h{int(e)}")
  gparnet.Scale(1./gparnet.Integral())
  histos.append(gparnet)
  legendLines.append(f"ParNet {e}GeV")
  # gpart = fpart.Get(f"h{int(e)}")
  # gpart.Scale(1./gpart.Integral())
  # histos.append(gpart)
  # legendLines.append(f"CaloPart {e}GeV")
  # Make a canvas to put the plot on.
  # We don't want log axes for this plot, 
  # but if you do you can control them here.
  c = ROOT.TCanvas("canvas",'',0,0,1024,768)
  c.SetLogx(False)
  c.SetLogy(False)
  c.SetGridx(0)
  c.SetGridy(0)

  # Decide what x and y range to use in the display.
  xRange = [-3.2,3.2]
  yRange = [0.9,1.1]

  # Decide what colours to use.
  # These ones look decent, but obviously use
  # whatever you like best.
  goodColours = [ROOT.kCyan+2,ROOT.kBlue+1,ROOT.kMagenta+1,ROOT.kOrange,ROOT.kBlack]

  # Make a legend.
  # These are the locations of the left side, bottom side, right
  # side, and top, as fractions of the canvas.
  legend = ROOT.TLegend(0.2,0.72,0.42,0.92)
  # Make the text a nice fond, and big enough
  legend.SetTextFont(42)
  legend.SetTextSize(0.04)
  # A few more formatting things .....
  legend.SetBorderSize(0)
  legend.SetLineColor(0)
  legend.SetLineStyle(1)
  legend.SetLineWidth(3)
  legend.SetFillColor(0)
  legend.SetFillStyle(0)

  # Draw each histogram.
  # You really shouldn't put two histograms with different
  # x axes on the same plot - I'm only doing it here
  # to show you how to draw multiple plots on the same
  # canvas.
  for histo, line in zip(histos,legendLines) :

    index = histos.index(histo)
    colour = goodColours[index]

    # Set up marker to look nice
    histo.SetMarkerColor(colour)
    histo.SetMarkerSize(1)  
    histo.SetMarkerStyle(20+index)

    # Set up line to look nicepl
    histo.SetLineColor(colour)
    histo.SetLineWidth(3)
    # 如果是g_60线，设置为虚线
    if "0%" in line:
      histo.SetLineStyle(2)  # 虚线
    else:
      histo.SetLineStyle(1)  # 实线

    # Make sure we don't get a fill
    histo.SetFillColor(0)
    histo.GetXaxis().SetNdivisions(505)

    # Label my axes!!
    histo.GetXaxis().SetTitle("Predicted Energy[MeV]")
    histo.GetYaxis().SetTitle("Events/bin")
    # Move the label around if you want
    histo.GetYaxis().SetTitleOffset(1.5)

    # Set the limit for the axes
    histo.GetYaxis().SetRangeUser(0.001,histo.GetMaximum()*1.5)
    histo.GetXaxis().SetRangeUser(xmin,xmax)

    if index==0 :
      histo.Draw("H") # Draw data points (you'll get error bars by default)
    else :
      histo.Draw("H SAME") # SAME means don't get rid of the previous stuff on the canvas

    # Fill entry into legend
    # "PL" means both the line and point style
    # will show up in the legend.
    legend.AddEntry(histo,line,"PL")

  # Actually draw the legend
  legend.Draw()

  # This is one way to draw text on the plot
  myLatex = ROOT.TLatex()
  myLatex.SetTextColor(ROOT.kBlack)
  myLatex.SetNDC()

  # Put an VLAST-P Internal label
  # I think it has to be Helvetica
  myLatex.SetTextSize(0.05)
  myLatex.SetTextFont(72)
  # These are the x and y coordinates of the bottom left corner of the text
  # as fractions of the canvas
  myLatex.DrawLatex(0.18,0.18,"CEPC")
  # Now we switch back to normal font for the "Internal"
  myLatex.SetTextFont(42)
  myLatex.DrawLatex(0.35,0.18,"AHCAL")

  # Update the canvas
  c.Update()

  # Save the output as a .eps, a .C, and a .root
  c.SaveAs(f"{int(e)}GeV.png")
  
if __name__ == "__main__":
  xmaxs=[250,250,450,600,800,1000,1200,1400,1600,2000,2400]
  es = [5,10,20,30,40,50,60,70,80,100]
  for i in range(len(es)):
    plot_e(es[i],1000.,es[i]*1600.)
    plot_mc(es[i])

