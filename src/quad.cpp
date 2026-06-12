#include "include/quad.h"
#include <cmath>

Quad::Quad() {
    topLeftTree = NULL;
    topRightTree = NULL;
    botLeftTree = NULL;
    botRightTree = NULL;
}

void Quad::set_boundaries(float ltx, float lty, float brx, float bry) {
    topLeftPos[0] = ltx;
    topLeftPos[1] = lty;
    botRightPos[0] = brx;
    botRightPos[1] = brx;
}

void Quad::add_child(Particle *p) {
    bool l;
    bool r;
    bool t;
    bool b;

    /* TODO:
        how to calculate the force with barnes hut.
        visualize the quadrants if possible. maybe 
        show step-by-step execution via arrow keys on keyboard.
    */

    if (botRightPos[0] / 2 > p->pos[0]) {
        l = true;
    } else {
        r = true;
    }

    if (botRightPos[1] / 2 > p->pos[1]) {
        t = true;
    } else {
        b = true;
    }

    Quad *tempQuad;
    if (t && l) {
        tempQuad = topLeftTree;
    } else if (t && r) {
        tempQuad = topRightTree;
    } else if (b && l) {
        tempQuad = botLeftTree;
    } else if (b && r) {
        tempQuad = botRightTree;
    }

    if (tempQuad == NULL) {
        tempQuad = new Quad();
    }
    if (tempQuad->child != NULL) {
        tempQuad->add_child(tempQuad->child);
        tempQuad->add_child(p);
        tempQuad->child = NULL;
    } else if (topLeftTree == NULL && topRightTree == NULL 
        && botLeftTree == NULL && botRightTree == NULL) {
        tempQuad->add_child(p);
    } else {
        tempQuad->child = p;
        tempQuad->total_mass += p->mass;
    }

    double comx = center_of_mass[0] * total_mass;
    double comy = center_of_mass[1] * total_mass;
    total_mass += p->mass;
    center_of_mass[0] = (comx + p->pos[0]*p->mass) / total_mass;
    center_of_mass[1] = (comy + p->pos[1]*p->mass) / total_mass;
}

// TODO: This is trash, rewrite it
// every quad should has center of mass
// even if the node is not their direct child but grandchild
// it should be included in the calculation.
// Calculate it every time a node is added
// not all at once, bcs that doesn't make sense
// void Quad::calc_center_of_mass() {
//     double x{};
//     double y{};
//     Quad *sub_quads[] = {topLeftTree, topRightTree, 
//                         botLeftTree, botRightTree};
//     for (int i = 0; i < 4; i++) {
//         Quad *tempQuad = sub_quads[i];
        
//         if (tempQuad->child != NULL) {
//             x += tempQuad->child->pos[0]*tempQuad->child->mass;
//             y += tempQuad->child->pos[1]*tempQuad->child->mass;
//         }
//     }

//     center_of_mass[0] = x / total_mass;
//     center_of_mass[1] = x / total_mass;
// }

void Quad::calc_force_from(Particle *p1, Particle *p2) {
    double dist = std::sqrt(
        std::pow(p1->pos[1] - p2->pos[1], 2) +
        std::pow(p1->pos[0] - p2->pos[0], 2)
    );
    double s = botRightPos[0] - topLeftPos[0];
    
    // if (current node is external node and it is not body x)
    // calculate the force exerted by current node
    // on the body x
    // and add that force to the body x's net force

    if (s / dist < theta) {
        // treat this internal node as a single body
        // and calculate the force it exerts on body x
        // and add this force to body x's net force    
    } else {
        // run the procedure recursively on
        // each of the current node's children
    }

    // not sure how this will be executed?
    // select a node and calculate others or both-ways?
    // what do the tutorial mean by the pair-wise??
    // read more

    // external node = a node that contains only one body
    // internal node = a node that contains multiple bodies/parent node
    
    // check s / d < theta
    // s = width of the region represented by the internal node
    // d = distance from the point
}
