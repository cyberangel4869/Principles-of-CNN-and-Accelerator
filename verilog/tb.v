`timescale 1ns/1ps

module top ();
    reg [7:0] A,B;
    wire [15:0] Y;
    mult8_8 MULT(Y,A,B);
    initial begin
        A = 8'd255;
        B = 8'd255;
        #10;
        $display("A=%0d,B=%0d,Y=%0d",A,B,Y);
    end

endmodule