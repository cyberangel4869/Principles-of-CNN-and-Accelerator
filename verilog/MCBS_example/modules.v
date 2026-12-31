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
        if(rst_n)begin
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
        end else begin
            i<=4'd0;
            j<=4'd0;
            for(q=0;q<8;q++)begin
                Valid_Col[q]<=8'b0;
                Valid_B[q]<=8'b0;
            end
            Valid_B_Index<=8'b0;
            Flag<=4'b0;
            ready<=1'b0;
        end
    end
endmodule