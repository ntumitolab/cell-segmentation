inputDir = "C:/Users/HC Hsieh/Desktop/3D single_cell_mito_analysis/MOCK_selected3D/";
outputDir = "C:/Users/HC Hsieh/Desktop/3D single_cell_mito_analysis/MOCK_selected3D_labeling/";
outputDir_csv = "C:/Users/HC Hsieh/Desktop/3D single_cell_mito_analysis/MOCK_selected3D_particlecsv/";
//inputDir = "C:/Users/HC Hsieh/Desktop/NTU Mito/Dr_Tsai/OTX_selected3D/";
//outputDir = "C:/Users/HC Hsieh/Desktop/NTU Mito/Dr_Tsai/OTX_selected3D_labeling/";
//outputDir_csv = "C:/Users/HC Hsieh/Desktop/NTU Mito/Dr_Tsai/OTX_selected3D_particle/";
list = getFileList(inputDir);
//list.length
for (g=0; g<list.length; g++) {
	open(inputDir + list[g]);
	run("8-bit");
	run("Connected Components Labeling","Type of result=8 bits");
	path_s = outputDir + list[g];
	//print(path_s)
	File.makeDirectory(path_s);

	run("8-bit");
	run("Image Sequence... ", "format=PNG save=["+path_s+"]"); 
	run("Analyze Regions 3D");
	name = list[g].substring(0, list[g].length() - 1);
	saveAs("Measurements", outputDir_csv+name+".csv");
	run("Close All");
	selectWindow(name+".csv");
	run("Close" );
	selectWindow("Log");
	run("Close" ); 
	
}

//open(inputDir);
//run("8-bit");
//run("Connected Components Labeling","Type of result=8 bits");
//run("8-bit");
//run("Analyze Regions 3D");
//saveAs("Measurements", "C:/Users/HC Hsieh/Desktop/NTU Mito/Dr_Tsai/OTX_selected3D/Results.csv");

