module Prepare (
    input wire clk,rst_n,
    input wire [7:0] V [0:7],
    input wire [7:0] B [0:7],
    output reg [7:0] Valid_Col [0:7],
    output reg [7:0] Valid_B [0:7],
    output reg [7:0] Valid_B_Index,
    output reg [3:0] Flag,
    output reg ready
);
    reg [3:0] i;
    reg [3:0] j;
    integer q;
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n)begin
            i<=4'd0;
            j<=4'd0;
            for(q=0;q<8;q++)begin
                Valid_Col[q]<=8'b0;
                Valid_B[q]<=8'b0;
            end
            Valid_B_Index<=8'b0;
            Flag<=4'b0;
            ready<=1'b0;
        end else begin
            if(i<8)begin//从V矩阵的最右一列开始遍历
            if({V[0][i],V[1][i],V[2][i],V[3][i],V[4][i],V[5][i],V[6][i],V[7][i]}==8'b0)begin//检测第i列全为0
                Valid_B_Index[i]<=1'b0;
                i <= i+1;
            end else begin
                Valid_B_Index[i]<=1'b1;
                Valid_Col[j]<={V[7][i],V[6][i],V[5][i],V[4][i],V[3][i],V[2][i],V[1][i],V[0][i]};
                Valid_B[j]<=B[i];
                Flag<=Flag+1'b1;
                i <= i+1;
                j <= j+1;
            end
        end else ready<=1'b1;
        end
    end
endmodule

module MAC (
    input wire clk,rst_n,en,
    input wire [7:0] A [0:7],
    input wire [7:0] Sign,
    input wire [7:0] Valid_Col,
    output reg [8:0] Y
);
    reg [8:0] L1[0:7];
    reg [9:0] L2[0:7];
    reg [10:0] L3[0:3];
    reg [11:0] L4[0:1];
    reg [12:0] L5;
    integer i;

    always @(posedge clk or negedge rst_n) begin
        if(!rst_n)begin
            for(i=0;i<8;i++)begin
                L1[i] <= 9'd0;
                L2[i] <= 10'd0;
            end
            for(i=0;i<4;i++)begin
                L3[i] <= 11'd0;
            end
            L4[0]<=12'd0;L4[1]<=12'd0;
            L5<=13'd0;Y<=9'd0;
        end else begin
            //L1-符号恢复，Sign 0为正，1为负 Sign Restore
            for(i=0;i<8;i++)begin
                L1[i] <= Sign[i] ? ~{1'b0,A[i]}+1'b1 : {1'b0,A[i]};
            end
            //L2-根据Valid_Col判断是否需要计算 And Array
            for(i=0;i<8;i++)begin
                L2[i] <= Valid_Col[i] ? {L1[i][8],L1[i]} : 10'd0;
            end
            //Tree Level Add Tree
            //L3-第一级加法树
            for(i=0;i<4;i++)begin
                L3[i] <= L2[2*i] + L2[2*i+1];
            end
            //L4-第二级加法树
            L4[0] <= L3[0] + L3[1];
            L4[1] <= L3[2] + L3[3];
            //L5-第三级加法树
            L5 <= L4[0] + L4[1];
            //输出截断
            Y <= L5[8:0];
        end
    end
    
endmodule