#!/bin/bash
predict(){
	python predict.py --input /mnt/AHCAL/test/MC/MC_pi_$1.root
}

for i in `ls /mnt/AHCAL/test/MC/*.root`;do
{
        i2=${i##*\/}
        i3=${i2##*_}
        energy=${i3%.*}
        predict "$energy" 
	#echo $energy
}&
done
wait
#root -l -b -q fit.cxx
