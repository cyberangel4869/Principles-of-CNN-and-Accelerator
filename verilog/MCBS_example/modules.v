module Prepare (
    input wire clk,rst_n,
    input wire [7:0] V [0:7],
    input wire [7:0] B [0:7],
    output reg [7:0] Valid_Col [0:7],
    output reg [7:0] Valid_B [0:7],
    output reg [7:0] Valid_B_Index,
    output reg [3:0] Flag
);
    integer i,j;
    always @(*) begin
        for(j=0;j<8;j++)begin
            Valid_B_Index[j]<=(V[0][j]|V[1][j]|V[2][j]|V[3][j]|V[4][j]|V[5][j]|V[6][j]|V[7][j]);
        end
    end
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n)begin
            for(i=0;i<8;i++)begin
                Valid_Col[i]<=8'b0;
                Valid_B[i]<=8'b0;
            end
            Flag<=4'b0;
        end else begin
            for(i=0;i<8;i++)begin
                Valid_B[i] <= Valid_B_Index[i]?B[i]:8'd0;
                Valid_Col[i] <= Valid_B_Index[i]?{V[7][i],V[6][i],V[5][i],V[4][i],V[3][i],V[2][i],V[1][i],V[0][i]}:8'd0;
            end
            Flag <= Valid_B_Index[0]+Valid_B_Index[1]+Valid_B_Index[2]+Valid_B_Index[3]
            +Valid_B_Index[4]+Valid_B_Index[5]+Valid_B_Index[6]+Valid_B_Index[7];
        end
    end
endmodule

module MAC (
    input wire clk,rst_n,en,
    input wire [7:0] A [0:7],
    input wire [7:0] Sign,
    input wire [7:0] Valid_Col,
    output reg signed [8:0] Y
);
    reg [8:0] L1[0:7];
    reg [9:0] L2[0:3];
    reg [10:0] L3[0:1];
    reg [11:0] L4;
    integer i;

    always @(posedge clk or negedge rst_n) begin
        if(!rst_n)begin
            for(i=0;i<8;i++)begin
                L1[i] <= 9'd0;
            end
            for(i=0;i<4;i++)begin
                L2[i] <= 10'd0;
            end
            L3[0]<=11'd0;L3[1]<=11'd0;
            L4<=12'd0;Y<=9'd0;
        end else begin
            //L1-符号恢复并用Valid_Col判断是否需要计算，Sign 0为正，1为负 Sign Restore And Array
            for(i=0;i<8;i++)begin
                L1[i] <= Valid_Col[i] ? (Sign[i] ? ~{1'b0,A[i]}+1'b1 : {1'b0,A[i]}) : 9'd0;
            end
            //Tree Level Add Tree
            //L2-第一级加法树
            for(i=0;i<4;i++)begin
                L2[i] <= L1[2*i] + L1[2*i+1];
            end
            //L3-第二级加法树
            L3[0] <= L2[0] + L2[1];
            L3[1] <= L2[2] + L2[3];
            //L4-第三级加法树
            L4 <= L3[0] + L3[1];
            //输出截断
            Y <= L4[8:0];
        end
    end
    
endmodule

module DSP (//工具自动将此模块推断为DSP硬件乘加单元
    input wire clk,
    input wire ce,
    input wire signed [8:0] a,
    input wire signed [8:0] b,
    input wire signed [17:0] c,
    output reg signed [17:0] p
);
    always @(posedge clk) begin
        if(ce)begin
            p <= a * b + c;
        end
    end
endmodule

module BUFF (//配套的寄存器
    input wire clk,
    input wire rst_n,
    input wire signed [17:0] D,
    output reg signed [17:0] Q
);
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) Q <= 18'd0;
        else Q <= D;
    end
endmodule