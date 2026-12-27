inputDir = "C:/Users/HC Hsieh/Desktop/3D single_cell_mito_analysis/MOCK_selected3D/";
outputDir = "C:/Users/HC Hsieh/Desktop/3D single_cell_mito_analysis/MOCK_selected3D_skeleton/";
outputDir_csv = "C:/Users/HC Hsieh/Desktop/3D single_cell_mito_analysis/MOCK_selected3D_skeletoncsv/";
//inputDir = "C:/Users/HC Hsieh/Desktop/NTU Mito/Dr_Tsai/OTX_selected3D/";
//outputDir = "C:/Users/HC Hsieh/Desktop/NTU Mito/Dr_Tsai/OTX_selected3D_skeleton/";
//outputDir_csv = "C:/Users/HC Hsieh/Desktop/NTU Mito/Dr_Tsai/OTX_selected3D_skeletoncsv/";
list = getFileList(inputDir);
//list.length
for (g=0; g<list.length; g++) {
	open(inputDir + list[g]);
	run("8-bit");
	run("Skeletonize (2D/3D)");
	path_s = outputDir + list[g];
	//print(path_s)
	File.makeDirectory(path_s);

	run("8-bit");
	run("Image Sequence... ", "format=PNG save=["+path_s+"]"); 
	run("Analyze Skeleton (2D/3D)","show detailed infor");
	name = list[g].substring(0, list[g].length() - 1);
	selectWindow("Branch information");
	saveAs("Measurements", outputDir_csv+name+" Branch information.csv");
	run("Close" );
	selectWindow("Results");
	saveAs("Measurements", outputDir_csv+name+" Results.csv");
	run("Close" );
	run("Close All");
	
	
}

//open(inputDir);
//run("8-bit");
//run("Connected Components Labeling","Type of result=8 bits");
//run("8-bit");
//run("Analyze Regions 3D");
//saveAs("Measurements", "C:/Users/HC Hsieh/Desktop/NTU Mito/Dr_Tsai/OTX_selected3D/Results.csv");

