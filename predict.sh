#!/bin/bash
DIR=`pwd`
models=( "MLP" "CNN" "Hybrid" "ParNet")
for m in ${models[@]};do
{
	cd $DIR/$m/predict
	. predict.sh &
}
done
