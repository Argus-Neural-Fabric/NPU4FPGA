`ifndef ANF_MEM_MODEL_SVH
`define ANF_MEM_MODEL_SVH

class anf_mem_model extends uvm_object;
    `uvm_object_utils(anf_mem_model)

    longint unsigned base_addr;
    int unsigned     mem_size;
    byte unsigned    mem[];

    function new(string name = "anf_mem_model");
        super.new(name);
        base_addr = 64'h0;
        mem_size  = 0;
    endfunction

    function void allocate(longint unsigned base, int unsigned size_bytes);
        base_addr = base;
        mem_size  = size_bytes;
        mem       = new[size_bytes];
        for (int unsigned i = 0; i < size_bytes; i++) begin
            mem[i] = 8'h00;
        end
    endfunction

    function bit in_range(longint unsigned addr);
        return (addr >= base_addr) && ((addr - base_addr) < mem_size);
    endfunction

    function byte unsigned read_byte(longint unsigned addr);
        if (!in_range(addr)) begin
            `uvm_error("MEM_OOB", $sformatf("Read OOB addr=0x%0h (base=0x%0h size=0x%0h)", addr, base_addr, mem_size))
            return 8'hEE;
        end
        return mem[addr - base_addr];
    endfunction

    function void write_byte(longint unsigned addr, byte unsigned val);
        if (!in_range(addr)) begin
            `uvm_error("MEM_OOB", $sformatf("Write OOB addr=0x%0h (base=0x%0h size=0x%0h)", addr, base_addr, mem_size))
            return;
        end
        mem[addr - base_addr] = val;
    endfunction

    function logic [127:0] read_word128(longint unsigned addr);
        logic [127:0] data;
        data = '0;
        for (int i = 0; i < 16; i++) begin
            data[i*8 +: 8] = read_byte(addr + i);
        end
        return data;
    endfunction

    function void write_word128(longint unsigned addr, logic [127:0] data, logic [15:0] strb);
        for (int i = 0; i < 16; i++) begin
            if (strb[i]) begin
                write_byte(addr + i, data[i*8 +: 8]);
            end
        end
    endfunction

    function void write_word256(longint unsigned offset, logic [255:0] data);
        for (int i = 0; i < 32; i++) begin
            write_byte(base_addr + offset + i, data[i*8 +: 8]);
        end
    endfunction

    function int unsigned load_bin(string path, longint unsigned offset = 0);
        int fd;
        int n;
        int unsigned total;
        byte unsigned chunk[0:4095];
        fd = $fopen(path, "rb");
        if (fd == 0) begin
            `uvm_fatal("MEM_IO", $sformatf("Failed to open binary file for read: %s", path))
        end
        total = 0;
        while (!$feof(fd)) begin
            n = $fread(chunk, fd);
            if (n <= 0) break;
            if (offset + total + n > mem_size) begin
                $fclose(fd);
                `uvm_fatal("MEM_IO", $sformatf("Binary %s exceeds DDR buffer size (%0d > %0d)", path, offset + total + n, mem_size))
            end
            for (int i = 0; i < n; i++) begin
                mem[offset + total + i] = chunk[i];
            end
            total += n;
        end
        $fclose(fd);
        return total;
    endfunction

    function void dump_bin(string path, longint unsigned offset, int unsigned len);
        int fd;
        fd = $fopen(path, "wb");
        if (fd == 0) begin
            `uvm_fatal("MEM_IO", $sformatf("Failed to open binary file for write: %s", path))
        end
        for (int unsigned i = 0; i < len; i++) begin
            $fwrite(fd, "%c", mem[offset + i]);
        end
        $fclose(fd);
    endfunction

    function int compare_bin(string golden_path, longint unsigned ddr_offset, int unsigned len,
                             longint unsigned golden_offset = 0, int max_print = 10);
        int fd;
        int n;
        int unsigned pos;
        int mismatches;
        byte unsigned chunk[0:4095];
        fd = $fopen(golden_path, "rb");
        if (fd == 0) begin
            `uvm_fatal("MEM_IO", $sformatf("Failed to open golden file: %s", golden_path))
        end
        if (golden_offset > 0) begin
            void'($fseek(fd, golden_offset, 0));
        end
        pos = 0;
        mismatches = 0;
        while (pos < len) begin
            int req;
            req = ((len - pos) > 4096) ? 4096 : (len - pos);
            n = $fread(chunk, fd, 0, req);
            if (n <= 0) begin
                `uvm_error("MEM_CMP", $sformatf("Unexpected EOF in %s at %0d/%0d", golden_path, pos, len))
                mismatches += (len - pos);
                break;
            end
            for (int i = 0; i < n; i++) begin
                byte unsigned got;
                byte unsigned exp;
                got = mem[ddr_offset + pos + i];
                exp = chunk[i];
                if (got !== exp) begin
                    if (mismatches < max_print) begin
                        `uvm_error("MEM_CMP", $sformatf("DDR mismatch @ off=0x%0h (idx=%0d): got=0x%02h exp=0x%02h",
                                   ddr_offset + pos + i, pos + i, got, exp))
                    end
                    mismatches++;
                end
            end
            pos += n;
        end
        $fclose(fd);
        return mismatches;
    endfunction
endclass

`endif
