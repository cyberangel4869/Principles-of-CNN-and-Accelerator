`timescale 1ps/1ps
//Prepare预处理模块仿真激励
module testbench ();
    reg clk,rst_n;
    reg [7:0] V [0:7];
    reg [7:0] B [0:7];
    wire [7:0] Valid_Col [0:7];
    wire [7:0] Valid_B [0:7];
    wire [7:0] Valid_B_Index;
    wire [3:0] Flag;
    wire ready;

    integer i;

    Prepare P(
        .clk(clk),
        .rst_n(rst_n),
        .V(V),
        .B(B),
        .Valid_Col(Valid_Col),
        .Valid_B(Valid_B),
        .Valid_B_Index(Valid_B_Index),
        .Flag(Flag),
        .ready(ready)
    );

    initial begin
        $dumpfile("wave.vcd");
        $dumpvars(0,testbench);
    end

    initial begin
        clk=1'b0;
        forever begin
            #5 clk = ~clk;
        end
    end

    initial begin
        V[0][7:0]=8'b00000010;
        V[1][7:0]=8'b00011010;
        V[2][7:0]=8'b01000000;
        V[3][7:0]=8'b00011000;
        V[4][7:0]=8'b00001010;
        V[5][7:0]=8'b01000010;
        V[6][7:0]=8'b00010000;
        V[7][7:0]=8'b00001000;

        B[0]=8'd1;
        B[1]=8'd2;
        B[2]=8'd3;
        B[3]=8'd4;
        B[4]=8'd5;
        B[5]=8'd6;
        B[6]=8'd7;
        B[7]=8'd8;

        
        rst_n=1'b0;
        #20;
        rst_n=1'b1;
        #100;
        $display("Valid_B_Index=%b",Valid_B_Index); 
        for(i=0;i<8;i++) $display("Valid_B[%0d]=%d",i,Valid_B[i]);
        for(i=0;i<8;i++) $display("Valid_Col[%0d]=%b",i,Valid_Col[i]);
        $display("Flag=%d",Flag);
        $finish(1);
    end
endmodule