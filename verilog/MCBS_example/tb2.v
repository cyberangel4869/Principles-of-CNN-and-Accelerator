`timescale 1ps/1ps
//MAC模块仿真激励
module testbench ();
    reg clk,rst_n;
    reg [7:0] A [0:7];
    reg [7:0] Valid_Col;
    reg [7:0] Sign;
    wire [8:0] Y;
    wire Y_s;

    MAC M(
        .clk(clk),
        .rst_n(rst_n),
        .A(A),
        .Sign(Sign),
        .Valid_Col(Valid_Col),
        .Y(Y),
        .Y_s(Y_s)
    );

    initial begin
        $dumpfile("wave.vcd");
        $dumpvars(3,testbench);
    end

    initial begin
        clk=1'b0;
        forever begin
            #5 clk = ~clk;
        end
    end

    initial begin
        A[0]=8'd1;
        A[1]=8'd2;
        A[2]=8'd3;
        A[3]=8'd4;
        A[4]=8'd5;
        A[5]=8'd6;
        A[6]=8'd7;
        A[7]=8'd8;

        Sign=8'b01010101;
        Valid_Col=8'b11111111;

        $monitor("t=%0t,Y=%0d,Y_s=%b",$time,Y,Y_s);

        rst_n=1'b0;
        #20;
        rst_n=1'b1;
        #100;
        $finish(1);
    end
endmodule