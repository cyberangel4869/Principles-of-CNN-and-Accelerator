module mult8_1 (
    output reg [7:0] Y,
    input wire [7:0] A,
    input wire b
);
    always @(*) begin
        if(b==1'b1) Y = A;
        else Y = 8'b0;
    end
endmodule

module mult8_2 (
    output wire [9:0] Y,
    input wire [7:0] A,
    input wire [1:0] B
);
    wire [7:0] t_low,t_high;
    mult8_1 m1(t_low,A,B[0]);
    mult8_1 m2(t_high,A,B[1]);
    assign Y = t_low + (t_high<<1);
endmodule

module mult8_4 (
    output wire [11:0] Y,
    input wire [7:0] A,
    input wire [3:0] B
);
    wire [9:0] t_low,t_high;
    mult8_2 m1(t_low,A,B[1:0]);
    mult8_2 m2(t_high,A,B[3:2]);
    assign Y = t_low + (t_high<<2);
endmodule

module mult8_8 (
    output wire [15:0] Y,
    input wire [7:0] A,
    input wire [7:0] B
);
    wire [11:0] t_low,t_high;
    mult8_4 m1(t_low,A,B[3:0]);
    mult8_4 m2(t_high,A,B[7:4]);
    assign Y = t_low + (t_high<<4);
endmodule