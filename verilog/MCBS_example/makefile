SOURCE = ./modules.v ./tb1.v
OUT = sim.vvp

all: run

compile:
	@echo "========正在编译========"
	iverilog -g2012 -o $(OUT) $(SOURCE)
	@echo "========编译成功========"

run:compile
	@echo ""
	@echo "========开始仿真========"
	vvp $(OUT)
	@echo "========仿真完成========"

wave:run
	gtkwave wave.vcd &
	@echo ">>> 波形已在新窗口打开"

clean:
	rm -f $(OUT) wave.vcd
	@echo ">>> 临时文件已删除"

help:
	@echo "源文件目录:$(SOURCE)"
	@echo "1.make  编译源文件并显示仿真结果"
	@echo "2.make compile  只编译源文件，编译结果放在$(OUT)中"
	@echo "3.make wave  编译仿真并显示波形"
	@echo "4.make clean  删除临时文件"